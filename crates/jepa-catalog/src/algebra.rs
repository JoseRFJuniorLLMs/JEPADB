//! A álgebra que o vigia e os adaptadores usam, e mais nada.
//!
//! Matrizes densas em `f64`, por linhas. São contas de segundo plano: uma por
//! janela do vigia, uma por época nova. Escrita aqui para não trazer uma
//! biblioteca inteira por três funções.

use std::fmt;

/// Matriz densa, linha por linha.
#[derive(Clone, PartialEq)]
pub struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl fmt::Debug for Mat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Mat({}x{})", self.rows, self.cols)
    }
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// `data` tem `rows × cols` números, linha por linha.
    pub fn from_f32(rows: usize, cols: usize, data: &[f32]) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self {
            rows,
            cols,
            data: data.iter().map(|x| *x as f64).collect(),
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    pub fn row_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn transposed(&self) -> Self {
        let mut t = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for (j, x) in self.row(i).iter().enumerate() {
                t.data[j * self.rows + i] = *x;
            }
        }
        t
    }

    /// Tira de cada coluna a média dela.
    pub fn center(&mut self) {
        let mut mean = vec![0.0; self.cols];
        for i in 0..self.rows {
            axpy(&mut mean, 1.0, self.row(i));
        }
        mean.iter_mut().for_each(|m| *m /= self.rows.max(1) as f64);
        for i in 0..self.rows {
            axpy(self.row_mut(i), -1.0, &mean);
        }
    }

    /// `self' × b`.
    pub fn t_mul(&self, b: &Mat) -> Mat {
        assert_eq!(self.rows, b.rows);
        let mut out = Mat::zeros(self.cols, b.cols);
        for (ra, rb) in self.row_pairs(b) {
            for (i, x) in ra.iter().enumerate() {
                if *x != 0.0 {
                    axpy(out.row_mut(i), *x, rb);
                }
            }
        }
        out
    }

    fn row_pairs<'a>(&'a self, b: &'a Mat) -> impl Iterator<Item = (&'a [f64], &'a [f64])> {
        (0..self.rows).map(move |i| (self.row(i), b.row(i)))
    }

    /// `self × self'`: o produto interno de cada par de linhas.
    pub fn gram_of_rows(&self) -> Mat {
        let n = self.rows;
        let mut g = Mat::zeros(n, n);
        // Aos pedaços, para duas linhas caberem juntas no cache mais rápido.
        for from in (0..self.cols).step_by(1024) {
            let to = (from + 1024).min(self.cols);
            for i in 0..n {
                let ri = &self.row(i)[from..to];
                for j in 0..=i {
                    g.data[i * n + j] += dot(ri, &self.row(j)[from..to]);
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                g.data[j * n + i] = g.data[i * n + j];
            }
        }
        g
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Oito somas em paralelo: o compilador as põe em registradores largos.
    let mut acc = [0.0f64; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f64 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f64>() + rest
}

/// `y += a × x`.
pub fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

/// Os valores singulares **ao quadrado** de `x`: os autovalores de `x'x`, sem os
/// que são zero por construção. Trabalha no lado menor.
pub fn squared_singular_values(x: &Mat) -> Vec<f64> {
    let g = if x.cols <= x.rows {
        x.transposed().gram_of_rows()
    } else {
        x.gram_of_rows()
    };
    let mut v = symmetric_eigenvalues(g);
    v.iter_mut().for_each(|l| *l = l.max(0.0));
    v
}

/// Autovalores de uma matriz simétrica, em ordem crescente.
///
/// Householder até a forma tridiagonal, depois QL implícito: são os métodos do
/// EISPACK (`tred1` e `tql1`), na forma para memória por linhas.
pub fn symmetric_eigenvalues(mut a: Mat) -> Vec<f64> {
    assert_eq!(a.rows, a.cols);
    let n = a.rows;
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    let mut p = vec![0.0; n];
    // Zera a linha `i` da matriz `0..=i`, do fim para o começo.
    for i in (1..n).rev() {
        let (upper, row) = a.data.split_at_mut(i * n);
        let v = &mut row[..i];
        let scale: f64 = v.iter().map(|x| x.abs()).sum();
        let tail: f64 = v[..i - 1].iter().map(|x| x.abs()).sum();
        if tail <= f64::EPSILON * f64::EPSILON * scale || scale == 0.0 {
            e[i] = v[i - 1];
            continue;
        }
        v.iter_mut().for_each(|x| *x /= scale);
        let mut h = dot(v, v);
        let f = v[i - 1];
        let g = -h.sqrt().copysign(f);
        e[i] = scale * g;
        h -= f * g;
        v[i - 1] = f - g;
        // p = A v / h, usando só o triângulo de baixo.
        p[..i].fill(0.0);
        for j in 0..i {
            let r = &upper[j * n..j * n + j + 1];
            let s = dot(&r[..j], &v[..j]) + r[j] * v[j];
            p[j] += s;
            let vj = v[j];
            axpy(&mut p[..j], vj, &r[..j]);
        }
        p[..i].iter_mut().for_each(|x| *x /= h);
        let k = dot(&p[..i], v) / (2.0 * h);
        axpy(&mut p[..i], -k, v);
        // A -= v p' + p v'
        for j in 0..i {
            let r = &mut upper[j * n..j * n + j + 1];
            let (vj, pj) = (v[j], p[j]);
            for (r, (pk, vk)) in r.iter_mut().zip(p.iter().zip(v.iter())) {
                *r -= vj * pk + pj * vk;
            }
        }
    }
    for (i, d) in d.iter_mut().enumerate() {
        *d = a.data[i * n + i];
    }
    tridiagonal_ql(&mut d, &mut e);
    d.sort_by(f64::total_cmp);
    d
}

fn tridiagonal_ql(d: &mut [f64], e: &mut [f64]) {
    let n = d.len();
    if n == 0 {
        return;
    }
    e.rotate_left(1);
    e[n - 1] = 0.0;
    for l in 0..n {
        // Converge em duas ou três voltas; o teto só impede laço sem fim com NaN.
        for _ in 0..64 {
            let m = (l..n - 1)
                .find(|&m| e[m].abs() <= f64::EPSILON * (d[m].abs() + d[m + 1].abs()))
                .unwrap_or(n - 1);
            if m == l {
                break;
            }
            let g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            let mut g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut early = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    early = true;
                    break;
                }
                s = f / r;
                c = g / r;
                let q = d[i + 1] - p;
                let r = (d[i] - q) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = q + p;
                g = c * r - b;
            }
            if !early {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
}

/// O fator ortogonal de `m`, quadrada: com `m = U S V'`, devolve `U V'`. É a
/// rotação (com ou sem espelho) mais próxima de `m`.
///
/// Jacobi de um lado só: gira pares de linhas até todas ficarem perpendiculares.
/// Direções que `m` zera não têm resposta única; são completadas com uma base
/// qualquer, e o resultado continua ortogonal.
pub fn orthogonal_factor(m: &Mat) -> Mat {
    assert_eq!(m.rows, m.cols);
    let n = m.rows;
    // Linhas de `a` = colunas de `m`; no fim, `a[i] = s_i u_i` e `v[i] = v_i`.
    let mut a = m.transposed();
    let mut v = Mat::zeros(n, n);
    (0..n).for_each(|i| v.data[i * n + i] = 1.0);
    for _ in 0..40 {
        let mut turned = false;
        for i in 0..n {
            for j in i + 1..n {
                let (ai, aj) = two_rows(&mut a, i, j);
                let (x, y, z) = (dot(ai, ai), dot(aj, aj), dot(ai, aj));
                if z.abs() <= 1e-14 * (x * y).sqrt() || z == 0.0 {
                    continue;
                }
                turned = true;
                let t = (y - x) / (2.0 * z);
                let t = 1.0 / (t.abs() + t.hypot(1.0)).copysign(t);
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                rotate(ai, aj, c, s);
                let (vi, vj) = two_rows(&mut v, i, j);
                rotate(vi, vj, c, s);
            }
        }
        if !turned {
            break;
        }
    }
    let norms: Vec<f64> = (0..n).map(|i| dot(a.row(i), a.row(i)).sqrt()).collect();
    let floor = norms.iter().cloned().fold(0.0, f64::max) * 1e-12 * n as f64;
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut lost = Vec::new();
    for (i, s) in norms.iter().enumerate() {
        if *s > floor {
            a.row_mut(i).iter_mut().for_each(|x| *x /= s);
            basis.push(a.row(i).to_vec());
        } else {
            lost.push(i);
        }
    }
    let mut axis = 0;
    for i in lost {
        let u = loop {
            let mut u = vec![0.0; n];
            u[axis] = 1.0;
            axis += 1;
            // Duas passadas: uma só perde ortogonalidade quando sobra pouco.
            for _ in 0..2 {
                for b in &basis {
                    let k = dot(&u, b);
                    axpy(&mut u, -k, b);
                }
            }
            let norm = dot(&u, &u).sqrt();
            if norm > 0.5 / (n as f64).sqrt() {
                u.iter_mut().for_each(|x| *x /= norm);
                break u;
            }
        };
        a.row_mut(i).copy_from_slice(&u);
        basis.push(u);
    }
    a.t_mul(&v)
}

fn two_rows(m: &mut Mat, i: usize, j: usize) -> (&mut [f64], &mut [f64]) {
    let n = m.cols;
    let (a, b) = m.data.split_at_mut(j * n);
    (&mut a[i * n..(i + 1) * n], &mut b[..n])
}

fn rotate(a: &mut [f64], b: &mut [f64], c: f64, s: f64) {
    for (a, b) in a.iter_mut().zip(b) {
        let t = *a;
        *a = c * t - s * *b;
        *b = s * t + c * *b;
    }
}

/// Resolve `a × x = b` com `a` simétrica e positiva (Cholesky). `None` se ela
/// não for positiva.
pub fn solve_positive(mut a: Mat, b: &Mat) -> Option<Mat> {
    assert!(a.rows == a.cols && a.rows == b.rows);
    let n = a.rows;
    for i in 0..n {
        let (done, rest) = a.data.split_at_mut(i * n);
        let ri = &mut rest[..n];
        for j in 0..i {
            let rj = &done[j * n..j * n + j + 1];
            ri[j] = (ri[j] - dot(&ri[..j], &rj[..j])) / rj[j];
        }
        let d = ri[i] - dot(&ri[..i], &ri[..i]);
        if !(d > 0.0 && d.is_finite()) {
            return None;
        }
        ri[i] = d.sqrt();
    }
    let mut x = b.clone();
    let c = x.cols;
    for i in 0..n {
        let (done, rest) = x.data.split_at_mut(i * c);
        let xi = &mut rest[..c];
        for j in 0..i {
            axpy(xi, -a.data[i * n + j], &done[j * c..(j + 1) * c]);
        }
        xi.iter_mut().for_each(|v| *v /= a.data[i * n + i]);
    }
    for i in (0..n).rev() {
        let (head, done) = x.data.split_at_mut((i + 1) * c);
        let xi = &mut head[i * c..];
        for j in i + 1..n {
            let k = (j - i - 1) * c;
            axpy(xi, -a.data[j * n + i], &done[k..k + c]);
        }
        xi.iter_mut().for_each(|v| *v /= a.data[i * n + i]);
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn mat(rows: usize, cols: usize) -> impl Strategy<Value = Mat> {
        prop::collection::vec(-10.0..10.0f64, rows * cols).prop_map(move |data| Mat {
            rows,
            cols,
            data,
        })
    }

    fn sized() -> impl Strategy<Value = Mat> {
        (1usize..12, 1usize..12).prop_flat_map(|(r, c)| mat(r, c))
    }

    fn identity_error(q: &Mat) -> f64 {
        let g = q.t_mul(q);
        let n = g.rows;
        (0..n * n)
            .map(|k| (g.data[k] - f64::from(u8::from(k % (n + 1) == 0))).abs())
            .fold(0.0, f64::max)
    }

    proptest! {
        #[test]
        fn autovalores_batem_com_o_traco_e_com_os_dois_lados(x in sized()) {
            let a = squared_singular_values(&x);
            let b = squared_singular_values(&x.transposed());
            prop_assert_eq!(a.len(), x.rows.min(x.cols));
            let total: f64 = x.data.iter().map(|v| v * v).sum();
            prop_assert!((a.iter().sum::<f64>() - total).abs() <= 1e-9 * total.max(1.0));
            for (p, q) in a.iter().zip(&b) {
                prop_assert!((p - q).abs() <= 1e-8 * total.max(1.0), "{:?} {:?}", a, b);
            }
            // tr((x'x)^2) também é a soma dos quadrados dos autovalores.
            let g = x.t_mul(&x);
            let sq: f64 = g.data.iter().map(|v| v * v).sum();
            let got: f64 = a.iter().map(|v| v * v).sum();
            prop_assert!((got - sq).abs() <= 1e-8 * sq.max(1.0));
        }

        #[test]
        fn fator_ortogonal_e_ortogonal_e_o_mais_proximo(x in (1usize..10).prop_flat_map(|n| mat(n, n))) {
            let q = orthogonal_factor(&x);
            prop_assert!(identity_error(&q) < 1e-9);
            // `x = q h`, com `h` simétrica: é o que define o fator polar.
            let h = q.t_mul(&x);
            let scale = x.data.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            for i in 0..h.rows {
                for j in 0..i {
                    prop_assert!((h.row(i)[j] - h.row(j)[i]).abs() < 1e-7 * scale);
                }
            }
        }

        #[test]
        fn cholesky_resolve(x in (1usize..10).prop_flat_map(|n| (mat(n + 3, n), mat(n, 3)))) {
            let (x, b) = x;
            let mut a = x.t_mul(&x);
            let n = a.rows;
            (0..n).for_each(|i| a.data[i * n + i] += 1.0);
            let s = solve_positive(a.clone(), &b).unwrap();
            let back = a.transposed().t_mul(&s);
            for (p, q) in back.data.iter().zip(&b.data) {
                prop_assert!((p - q).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn diagonal_zero_e_matriz_sem_posto() {
        let mut d = Mat::zeros(5, 5);
        for (i, v) in [4.0, -1.0, 0.0, 9.0, 2.5].into_iter().enumerate() {
            d.data[i * 6] = v;
        }
        assert_eq!(symmetric_eigenvalues(d), [-1.0, 0.0, 2.5, 4.0, 9.0]);
        assert_eq!(symmetric_eigenvalues(Mat::zeros(3, 3)), [0.0; 3]);
        assert!(identity_error(&orthogonal_factor(&Mat::zeros(4, 4))) < 1e-12);
        let mut one = Mat::zeros(4, 4);
        one.data[2] = 3.0;
        assert!(identity_error(&orthogonal_factor(&one)) < 1e-12);
        assert!(solve_positive(Mat::zeros(2, 2), &Mat::zeros(2, 1)).is_none());
    }
}
