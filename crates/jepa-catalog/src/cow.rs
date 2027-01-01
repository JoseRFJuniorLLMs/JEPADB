//! Mapa ordenado que se copia de graça.
//!
//! O catálogo publica um retrato a cada commit, e cada leitor fica com o dele
//! até o fim. Copiar um mapa de um milhão de blocos por commit não serve; aqui
//! [`CowMap::clone`] copia um ponteiro, e mudar uma entrada copia só os nós do
//! caminho até ela. Quem segura o retrato antigo continua vendo o antigo.
//!
//! É uma árvore B+ em que cada filho é um `Arc`: `Arc::make_mut` altera no lugar
//! quando ninguém mais olha, e copia o nó quando alguém olha.

use std::borrow::Borrow;
use std::fmt;
use std::sync::Arc;

/// Entradas por nó. Uma mudança copia até `altura × MAX` entradas.
const MAX: usize = 64;
/// Abaixo disto, ao remover, o nó se junta com um vizinho.
const MIN: usize = 16;

#[derive(Clone)]
enum Node<K, V> {
    Leaf(Vec<(K, V)>),
    /// A chave de cada filho é a menor chave dentro dele.
    Inner(Vec<(K, Arc<Node<K, V>>)>),
}

/// Mapa ordenado, persistente: clonar é O(1), e mudar não altera os clones.
#[derive(Clone)]
pub struct CowMap<K, V> {
    root: Option<Arc<Node<K, V>>>,
    len: usize,
}

impl<K, V> Default for CowMap<K, V> {
    fn default() -> Self {
        Self { root: None, len: 0 }
    }
}

impl<K: fmt::Debug + Ord + Clone, V: fmt::Debug + Clone> fmt::Debug for CowMap<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<K: Ord + Clone, V: Clone> Node<K, V> {
    fn len(&self) -> usize {
        match self {
            Node::Leaf(v) => v.len(),
            Node::Inner(v) => v.len(),
        }
    }

    fn min_key(&self) -> &K {
        match self {
            Node::Leaf(v) => &v[0].0,
            Node::Inner(v) => &v[0].0,
        }
    }

    /// O filho onde `key` está ou estaria.
    fn child_for<Q: Ord + ?Sized>(v: &[(K, Arc<Node<K, V>>)], key: &Q) -> usize
    where
        K: Borrow<Q>,
    {
        v.partition_point(|(k, _)| k.borrow() <= key)
            .saturating_sub(1)
    }

    /// Devolve o valor antigo e, se o nó passou do tamanho, a metade direita.
    fn insert(&mut self, key: K, value: V) -> (Option<V>, Option<Arc<Self>>) {
        match self {
            Node::Leaf(v) => {
                let at = match v.binary_search_by(|(k, _)| k.cmp(&key)) {
                    Ok(i) => return (Some(std::mem::replace(&mut v[i].1, value)), None),
                    Err(i) => i,
                };
                v.insert(at, (key, value));
                let right = split(v, at).map(|r| Arc::new(Node::Leaf(r)));
                (None, right)
            }
            Node::Inner(v) => {
                let i = Self::child_for(v, &key);
                if key < v[i].0 {
                    v[i].0 = key.clone();
                }
                let (old, right) = Arc::make_mut(&mut v[i].1).insert(key, value);
                let Some(right) = right else {
                    return (old, None);
                };
                v.insert(i + 1, (right.min_key().clone(), right));
                let right = split(v, i + 1).map(|r| Arc::new(Node::Inner(r)));
                (old, right)
            }
        }
    }

    fn remove<Q: Ord + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        match self {
            Node::Leaf(v) => {
                let i = v.binary_search_by(|(k, _)| k.borrow().cmp(key)).ok()?;
                Some(v.remove(i).1)
            }
            Node::Inner(v) => {
                let i = Self::child_for(v, key);
                let old = Arc::make_mut(&mut v[i].1).remove(key)?;
                match v[i].1.len() {
                    0 => {
                        v.remove(i);
                    }
                    n => {
                        v[i].0 = v[i].1.min_key().clone();
                        if n < MIN && v.len() > 1 {
                            join(v, if i == 0 { 0 } else { i - 1 });
                        }
                    }
                }
                Some(old)
            }
        }
    }
}

/// Parte um nó cheio. Quem só acrescenta no fim deixa o nó da esquerda quase
/// cheio, e não pela metade: é o caso do catálogo, que cresce por passo.
fn split<T>(v: &mut Vec<T>, inserted: usize) -> Option<Vec<T>> {
    if v.len() <= MAX {
        return None;
    }
    let at = if inserted == v.len() - 1 {
        MAX - MIN / 2
    } else {
        v.len() / 2
    };
    Some(v.split_off(at))
}

/// Junta os filhos `i` e `i + 1`; se não couberem em um nó, reparte.
fn join<K: Ord + Clone, V: Clone>(v: &mut Vec<(K, Arc<Node<K, V>>)>, i: usize) {
    let (_, right) = v.remove(i + 1);
    let right = Arc::unwrap_or_clone(right);
    let extra = match (Arc::make_mut(&mut v[i].1), right) {
        (Node::Leaf(a), Node::Leaf(b)) => {
            a.extend(b);
            halve(a).map(Node::Leaf)
        }
        (Node::Inner(a), Node::Inner(b)) => {
            a.extend(b);
            halve(a).map(Node::Inner)
        }
        // Todas as folhas ficam à mesma altura, por construção.
        _ => unreachable!("vizinhos de alturas diferentes"),
    };
    if let Some(n) = extra {
        v.insert(i + 1, (n.min_key().clone(), Arc::new(n)));
    }
}

fn halve<T>(v: &mut Vec<T>) -> Option<Vec<T>> {
    (v.len() > MAX).then(|| v.split_off(v.len() / 2))
}

impl<K: Ord + Clone, V: Clone> CowMap<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let Some(root) = &mut self.root else {
            self.root = Some(Arc::new(Node::Leaf(vec![(key, value)])));
            self.len = 1;
            return None;
        };
        let (old, right) = Arc::make_mut(root).insert(key, value);
        if let Some(right) = right {
            let left = root.clone();
            *root = Arc::new(Node::Inner(vec![
                (left.min_key().clone(), left),
                (right.min_key().clone(), right),
            ]));
        }
        self.len += usize::from(old.is_none());
        old
    }

    pub fn remove<Q: Ord + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        // Procurar antes: remover o que não existe copiaria o caminho à toa.
        self.get(key)?;
        let root = self.root.as_mut()?;
        let old = Arc::make_mut(root).remove(key)?;
        self.len -= 1;
        loop {
            match &**root {
                n if n.len() == 0 => {
                    self.root = None;
                    break;
                }
                Node::Inner(v) if v.len() == 1 => {
                    let only = v[0].1.clone();
                    *root = only;
                }
                _ => break,
            }
        }
        Some(old)
    }

    pub fn get<Q: Ord + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        let mut node = self.root.as_deref()?;
        loop {
            match node {
                Node::Inner(v) => node = &v[Node::child_for(v, key)].1,
                Node::Leaf(v) => {
                    let i = v.binary_search_by(|(k, _)| k.borrow().cmp(key)).ok()?;
                    return Some(&v[i].1);
                }
            }
        }
    }

    pub fn contains_key<Q: Ord + ?Sized>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.get(key).is_some()
    }

    /// A maior entrada com chave até `key`, inclusive.
    pub fn last_le(&self, key: &K) -> Option<(&K, &V)> {
        let mut node = self.root.as_deref()?;
        loop {
            match node {
                Node::Inner(v) => node = &v[Node::child_for(v, key)].1,
                Node::Leaf(v) => {
                    let i = v.partition_point(|(k, _)| k <= key).checked_sub(1)?;
                    return Some((&v[i].0, &v[i].1));
                }
            }
        }
    }

    pub fn last(&self) -> Option<(&K, &V)> {
        let mut node = self.root.as_deref()?;
        loop {
            match node {
                Node::Inner(v) => node = &v[v.len() - 1].1,
                Node::Leaf(v) => return v.last().map(|(k, v)| (k, v)),
            }
        }
    }

    pub fn iter(&self) -> Iter<'_, K, V> {
        let mut it = Iter { stack: Vec::new() };
        if let Some(root) = self.root.as_deref() {
            it.stack.push((root, 0));
            it.down();
        }
        it
    }

    /// As entradas em ordem, a partir da primeira com chave `>= from`.
    pub fn iter_from<'a>(&'a self, from: &K) -> Iter<'a, K, V> {
        let mut it = Iter { stack: Vec::new() };
        let Some(mut node) = self.root.as_deref() else {
            return it;
        };
        loop {
            match node {
                Node::Inner(v) => {
                    let i = Node::child_for(v, from);
                    it.stack.push((node, i));
                    node = &v[i].1;
                }
                Node::Leaf(v) => {
                    it.stack.push((node, v.partition_point(|(k, _)| k < from)));
                    return it;
                }
            }
        }
    }

    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|(_, v)| v)
    }
}

/// As entradas de um [`CowMap`], em ordem de chave.
pub struct Iter<'a, K, V> {
    /// Da raiz até a folha; em cada nó, a posição atual.
    stack: Vec<(&'a Node<K, V>, usize)>,
}

impl<K, V> fmt::Debug for Iter<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Iter")
    }
}

impl<'a, K, V> Iter<'a, K, V> {
    /// Desce do topo da pilha até a primeira folha.
    fn down(&mut self) {
        while let Some((Node::Inner(v), i)) = self.stack.last() {
            let child = &*v[*i].1;
            self.stack.push((child, 0));
        }
    }
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let (node, i) = self.stack.last_mut()?;
            match node {
                Node::Leaf(v) => {
                    if let Some((k, val)) = v.get(*i) {
                        *i += 1;
                        return Some((k, val));
                    }
                    self.stack.pop();
                    if let Some((_, parent)) = self.stack.last_mut() {
                        *parent += 1;
                    }
                }
                Node::Inner(v) => {
                    if *i < v.len() {
                        self.down();
                    } else {
                        self.stack.pop();
                        if let Some((_, parent)) = self.stack.last_mut() {
                            *parent += 1;
                        }
                    }
                }
            }
        }
    }
}

impl<K: Ord + Clone, V: Clone> FromIterator<(K, V)> for CowMap<K, V> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let mut m = Self::new();
        for (k, v) in iter {
            m.insert(k, v);
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::collections::BTreeMap;

    /// Confere a altura igual das folhas, a ordem e as chaves dos filhos.
    fn check<K: Ord + Clone + fmt::Debug, V: Clone>(n: &Node<K, V>, root: bool) -> usize {
        assert!(n.len() <= MAX);
        assert!(root || n.len() > 0);
        match n {
            Node::Leaf(v) => {
                assert!(v.windows(2).all(|w| w[0].0 < w[1].0));
                1
            }
            Node::Inner(v) => {
                assert!(v.windows(2).all(|w| w[0].0 < w[1].0));
                let h: Vec<_> = v
                    .iter()
                    .map(|(k, c)| {
                        assert_eq!(k, c.min_key());
                        check(c, false)
                    })
                    .collect();
                assert!(h.windows(2).all(|w| w[0] == w[1]));
                h[0] + 1
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn faz_o_mesmo_que_o_mapa_da_biblioteca(
            ops in prop::collection::vec((any::<bool>(), 0u16..600, any::<u32>()), 0..2000),
        ) {
            let mut a = CowMap::new();
            let mut b = BTreeMap::new();
            for (put, k, v) in ops {
                if put {
                    prop_assert_eq!(a.insert(k, v), b.insert(k, v));
                } else {
                    prop_assert_eq!(a.remove(&k), b.remove(&k));
                }
                prop_assert_eq!(a.len(), b.len());
            }
            if let Some(r) = &a.root { check(r, true); }
            prop_assert!(a.iter().eq(b.iter()));
            prop_assert_eq!(a.last(), b.iter().next_back());
            for k in (0..620).step_by(7) {
                prop_assert_eq!(a.get(&k), b.get(&k));
                prop_assert_eq!(a.last_le(&k), b.range(..=k).next_back());
                prop_assert!(a.iter_from(&k).eq(b.range(k..)));
            }
        }

        #[test]
        fn o_clone_nao_muda(
            antes in prop::collection::vec((0u16..400, any::<u32>()), 0..800),
            depois in prop::collection::vec((any::<bool>(), 0u16..400, any::<u32>()), 0..800),
        ) {
            let mut a: CowMap<_, _> = antes.iter().copied().collect();
            let velho = a.clone();
            let esperado: BTreeMap<_, _> = antes.into_iter().collect();
            for (put, k, v) in depois {
                if put { a.insert(k, v); } else { a.remove(&k); }
            }
            prop_assert!(velho.iter().eq(esperado.iter()));
        }
    }

    #[test]
    fn quem_so_acrescenta_deixa_os_nos_cheios() {
        let m: CowMap<u32, ()> = (0..100_000).map(|k| (k, ())).collect();
        fn leaves<K, V>(n: &Node<K, V>) -> usize {
            match n {
                Node::Leaf(_) => 1,
                Node::Inner(v) => v.iter().map(|(_, c)| leaves(c)).sum(),
            }
        }
        let folhas = leaves(m.root.as_deref().unwrap());
        assert!(100_000 / folhas >= 50, "{folhas} folhas");
    }
}
