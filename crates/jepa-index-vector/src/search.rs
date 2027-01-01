//! A busca: varre tudo com a conta rápida, e confere com a lenta quem pode estar
//! entre os `k` mais próximos.

use crate::collection::{Collection, Page, Row, PAGE};
use crate::kernel::Prepared;
use crate::{Hit, Scope, StepRef};
use jepa_types::Lsn;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Abaixo disto, abrir linhas de execução custa mais do que economiza.
const MIN_ROWS_PER_THREAD: usize = 4096;

pub(crate) struct Found {
    pub hits: Vec<Hit>,
    /// Vetores que a versão do catálogo e o escopo deixaram entrar.
    pub admitted: u64,
}

/// Marca de quem não pode entrar na resposta.
const OUT: f32 = f32::INFINITY;

pub(crate) fn run(
    c: &Collection,
    query: &[f32],
    k: usize,
    min_gap: u32,
    at: Lsn,
    scope: &Scope<'_>,
    threads: usize,
) -> Found {
    let q = Prepared::new(c.metric, query);
    let admits = |r: &Row| {
        r.visible(at)
            && match scope {
                Scope::Only(f) => f(StepRef::of(r)),
                Scope::Diagnostic => true,
            }
    };

    // 1. Distância rápida de todos. Cada linha de execução pega a próxima página.
    let threads = threads.min(c.len() / MIN_ROWS_PER_THREAD).max(1);
    let next = AtomicUsize::new(0);
    let work = || {
        let mut scratch = vec![0f32; c.dim];
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(page) = c.pages.get(i) else {
                return done;
            };
            done.push((i, scan(&q, page, &admits, &mut scratch)));
        }
    };
    let mut pages: Vec<(usize, Vec<f32>)> = if threads == 1 {
        work()
    } else {
        thread::scope(|s| {
            let helpers: Vec<_> = (1..threads).map(|_| s.spawn(work)).collect();
            let mut all = work();
            for h in helpers {
                all.extend(h.join().expect("a varredura não entra em pânico"));
            }
            all
        })
    };
    pages.sort_unstable_by_key(|p| p.0);
    let fast = || {
        pages
            .iter()
            .flat_map(|(p, v)| v.iter().enumerate().map(move |(i, &d)| (p * PAGE + i, d)))
            .filter(|(_, d)| *d != OUT)
    };
    let admitted = fast().count();

    // 2. Com passos vizinhos afastados pode faltar gente: aí olha mais longe.
    let mut wanted = k;
    loop {
        let hits = nearest(c, &q, fast(), wanted);
        let complete = hits.len() >= admitted;
        let mut hits = spread(hits, min_gap);
        if hits.len() >= k || complete {
            hits.truncate(k);
            return Found {
                hits,
                admitted: admitted as u64,
            };
        }
        wanted = wanted.saturating_mul(4);
    }
}

fn scan(
    q: &Prepared<'_>,
    page: &Page,
    admits: &(impl Fn(&Row) -> bool + Sync),
    scratch: &mut [f32],
) -> Vec<f32> {
    page.rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            if admits(r) {
                q.fast(&page.data, i, page.inverse[i], scratch)
            } else {
                OUT
            }
        })
        .collect()
}

/// Os `k` mais próximos, certos em `f64`.
fn nearest(
    c: &Collection,
    q: &Prepared<'_>,
    fast: impl Iterator<Item = (usize, f32)> + Clone,
    k: usize,
) -> Vec<Hit> {
    // Ao menos `k` vetores têm distância verdadeira até `limit`. Logo, quem com
    // certeza passa dele não está entre os `k`.
    let mut worst: BinaryHeap<Ordered> = BinaryHeap::with_capacity(k.min(4096) + 1);
    for (_, d) in fast.clone().filter(|(_, d)| !d.is_nan()) {
        let high = q.bounds(d).1;
        if worst.len() < k {
            worst.push(Ordered(high));
        } else if worst.peek().is_some_and(|w| high < w.0) {
            worst.pop();
            worst.push(Ordered(high));
        }
    }
    let limit = match worst.peek() {
        Some(w) if worst.len() == k => w.0,
        _ => f32::INFINITY,
    };
    let mut hits: Vec<Hit> = fast
        .filter(|&(_, d)| d.is_nan() || q.bounds(d).0 <= limit)
        .map(|(i, _)| {
            let page = &c.pages[i / PAGE];
            let row = &page.rows[i % PAGE];
            Hit {
                at: StepRef::of(row),
                distance: q.exact(&page.data, i % PAGE),
                born: row.born,
            }
        })
        .collect();
    hits.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.at.cmp(&b.at)));
    hits.truncate(k);
    hits
}

/// Do mais próximo para o mais distante, tira quem está a menos de `min_gap`
/// passos de um que já ficou, na mesma trajetória.
fn spread(hits: Vec<Hit>, min_gap: u32) -> Vec<Hit> {
    if min_gap == 0 {
        return hits;
    }
    let mut kept: BTreeMap<_, Vec<u32>> = BTreeMap::new();
    hits.into_iter()
        .filter(|h| {
            let steps = kept.entry(h.at.trajectory).or_default();
            let free = steps.iter().all(|s| s.abs_diff(h.at.step) >= min_gap);
            if free {
                steps.push(h.at.step);
            }
            free
        })
        .collect()
}

#[derive(PartialEq)]
struct Ordered(f32);

impl Eq for Ordered {}
impl Ord for Ordered {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}
impl PartialOrd for Ordered {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
