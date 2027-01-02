//! A entrada: o que foi aceito chega ao disco ou é devolvido com erro, a fila tem
//! teto, e reenviar não duplica.

mod comum;
use comum::*;
use jepa_catalog::*;
use jepa_ingest::*;
use jepa_testkit::{Machine, Rng};
use jepa_types::*;
use std::sync::Arc;
use std::time::Duration;

const WEIGHTS: [u8; 32] = [1; 32];
/// Passo pequeno: 16 patches de 4 números.
const SMALL: usize = 4;

struct Bank {
    store: Arc<MemStore>,
    machine: Machine,
    ingest: Arc<Ingest>,
    epoch: EpochId,
}

impl Bank {
    fn new(config: IngestConfig) -> Self {
        let store = Arc::new(MemStore::default());
        let epoch = active(&store, 1);
        let machine = Machine::new(7);
        let ingest = Ingest::new(store.clone(), machine.env(), config).unwrap();
        Self {
            store,
            machine,
            ingest,
            epoch,
        }
    }

    fn spec(&self) -> TrackSpec {
        TrackSpec::new(self.epoch, Role::Shared, WEIGHTS)
    }

    fn track(&self, name: &str) -> (Camera, TrackWriter) {
        let c = self.store.camera(name);
        let w = self.ingest.writer(c.trajectory).unwrap();
        (c, w.track(&self.spec()).unwrap())
    }

    /// Os instantes de captura gravados em uma trilha, na ordem.
    fn stored(&self, track: TrackKey) -> Vec<i64> {
        let snap = self.store.snapshot();
        snap.blocks_in(track, 0..u32::MAX)
            .flat_map(|b| {
                let all = self.store.read_steps(&b.block, b.block.steps(), Want::ALL);
                all.unwrap()
            })
            .map(|d| d.ts_capture_us)
            .collect()
    }

    fn pass_ms(&self, ms: u64) {
        self.machine.clock.advance_us(ms * 1000);
    }
}

fn active(store: &MemStore, n: u8) -> EpochId {
    let e = store
        .with(|d| d.epoch(&format!("época {n}"), &epoch_spec(n, SMALL)))
        .unwrap();
    let check = EpochCheck {
        epoch: e,
        passed: true,
        reasons: Reasons::default().with(Reason::Passed),
        references: vec![(Role::Shared, Metrics::default())],
        actor: Actor::Watchdog(1),
        note: String::new(),
    };
    store
        .with(|d| d.push(Event::EpochChecked(check.clone())))
        .unwrap();
    e
}

/// O passo `i`, sempre o mesmo.
fn step(i: u32) -> StepInput {
    let mut rng = Rng::new(i as u64);
    let z: Vec<f32> = (0..PATCHES * SMALL).map(|_| rng.normal() as f32).collect();
    StepInput {
        ts_capture_us: i as i64,
        ..input(&z)
    }
}

fn steps(r: std::ops::Range<u32>) -> Vec<StepInput> {
    r.map(step).collect()
}

/// Um passo que a câmera perdeu.
fn lost(i: u32) -> StepInput {
    StepInput {
        ts_capture_us: i as i64,
        absent: vec![true; PATCHES],
        ..StepInput::default()
    }
}

#[test]
fn jepa_0001_r1_a_resposta_so_vem_depois_do_disco() {
    let b = Bank::new(IngestConfig::default());
    let (c, t) = b.track("a");
    let a = t.submit(0, &steps(0..20)).unwrap();
    assert_eq!((t.next_step(), t.durable_step()), (20, 0));
    assert!(a.poll().is_none());
    // Um bloco cheio espera companhia por 50 ms; os outros 4 passos, 200 ms.
    assert_eq!(b.ingest.pump(), Some(Duration::from_millis(50)));
    assert_eq!(b.ingest.status().ready_blocks, 1);
    b.pass_ms(50);
    assert_eq!(b.ingest.pump(), Some(Duration::from_millis(150)));
    assert_eq!(t.durable_step(), 16);
    assert!(a.poll().is_none(), "faltam 4 passos");
    b.pass_ms(150);
    b.ingest.pump();
    b.pass_ms(50);
    assert_eq!(b.ingest.pump(), None);
    let ack = a.poll().unwrap().unwrap();
    assert_eq!(ack.steps, 0..20);
    assert_eq!(ack.lsn, b.store.snapshot().lsn());
    assert_eq!(b.stored(c.track(b.epoch)), (0..20).collect::<Vec<i64>>());
    let s = b.ingest.status();
    assert_eq!((s.queued_bytes, s.committed_steps, s.commits), (0, 20, 2));
}

/// O que a entrada grava é o que recebeu, sem nenhuma perda.
#[test]
fn jepa_0004_r9_a_entrada_grava_sem_perda() {
    let b = Bank::new(IngestConfig::default());
    let (c, t) = b.track("a");
    let sent = steps(0..40);
    drop(t.submit(0, &sent).unwrap());
    b.ingest.flush();
    let snap = b.store.snapshot();
    let mut at = 0;
    for e in snap.blocks_in(c.track(b.epoch), 0..40) {
        let block = b.store.open(&e.block);
        for (i, e) in block.entries().iter().enumerate() {
            // Todo vetor inteiro, em todo passo: nada previsto, nada omitido.
            assert_eq!(e.keyframe_step, e.step_index);
            assert_eq!((e.n_residual, e.n_elided, e.err_rel_max), (0, 0, 0.0));
            let got = block.step_data(i, Want::ALL).unwrap();
            assert_eq!(got.patches, sent[at].patches);
            at += 1;
        }
    }
    assert_eq!(at, 40);
}

#[test]
fn jepa_0011_r4_muitas_cameras_em_um_registro_so() {
    let b = Bank::new(IngestConfig::default());
    let all: Vec<_> = (0..30).map(|i| b.track(&format!("c{i}"))).collect();
    let before = b.store.log_len();
    let tickets: Vec<Ticket> = all
        .iter()
        .map(|(_, t)| t.submit(0, &steps(0..16)).unwrap())
        .collect();
    b.pass_ms(50);
    b.ingest.pump();
    assert!(tickets.iter().all(|t| t.poll().unwrap().is_ok()));
    assert_eq!(b.store.log_len(), before + 1);
    b.store.check_rebuild();
}

#[test]
fn jepa_0001_r5_fila_cheia_recusa_inteiro_e_diz_quanto_esperar() {
    let max = 100_000;
    let b = Bank::new(IngestConfig {
        queue_max_bytes: max,
        ..IngestConfig::default()
    });
    let (c, t) = b.track("a");
    let mut sent = 0;
    let mut waited = 0;
    while sent < 2000 {
        match t.submit(sent, &steps(sent..sent + 10)) {
            Ok(_) => sent += 10,
            Err(Error::Busy { retry_after_ms }) => {
                // Nada do pedido recusado entrou.
                assert_eq!(t.next_step(), sent);
                assert!((1..=5000).contains(&retry_after_ms));
                waited += retry_after_ms;
                b.pass_ms(retry_after_ms);
                b.ingest.pump();
            }
            Err(e) => panic!("{e}"),
        }
        assert!(b.ingest.status().queued_bytes <= max);
    }
    b.ingest.flush();
    let s = b.ingest.status();
    assert!(s.refused > 0 && waited > 0, "{s:?}");
    assert_eq!((s.queued_bytes, s.committed_steps), (0, 2000));
    assert_eq!(b.stored(c.track(b.epoch)), (0..2000).collect::<Vec<i64>>());
    // O que nunca caberia é dito de uma vez, e não manda esperar.
    let big = t.submit(2000, &steps(2000..2400)).unwrap_err();
    assert_eq!(big.code(), "JEPA_E_TOO_LARGE");
}

#[test]
fn jepa_0009_r3_reenvio_igual_vale_e_diferente_e_conflito() {
    let b = Bank::new(IngestConfig::default());
    let (c, t) = b.track("a");
    let a = t.submit(0, &steps(0..40)).unwrap();
    b.pass_ms(50);
    b.ingest.pump();
    assert_eq!(t.durable_step(), 32);

    // Do disco, da fila, e com passos novos no fim: tudo no mesmo pedido.
    let again = t.submit(10, &steps(10..45)).unwrap();
    assert!(again.poll().is_none());
    assert_eq!(t.next_step(), 45);
    let old = t.submit(3, &steps(3..9)).unwrap();
    assert_eq!(old.poll().unwrap().unwrap().steps, 3..9);

    let mut wrong = steps(28..30);
    wrong[1].ts_capture_us += 1;
    let mut queued = steps(38..41);
    queued[0].patches[5] ^= 1;
    for (first, s) in [(28, &wrong), (38, &queued)] {
        let e = t.submit(first, s).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_CONFLICT", "{e}");
    }
    assert!(e_cita(&t.submit(28, &wrong).unwrap_err(), "passo 29"));

    b.ingest.flush();
    assert!(a.poll().unwrap().is_ok() && again.poll().unwrap().is_ok());
    assert_eq!(b.stored(c.track(b.epoch)), (0..45).collect::<Vec<i64>>());
    assert_eq!(b.ingest.status().repeated_steps, 30 + 6);
    b.store.check_rebuild();
}

fn e_cita(e: &Error, s: &str) -> bool {
    e.to_string().contains(s)
}

#[test]
fn jepa_0001_r7_passo_pulado_e_erro_e_buraco_se_declara() {
    let b = Bank::new(IngestConfig::default());
    let (c, t) = b.track("a");
    drop(t.submit(0, &steps(0..5)).unwrap());
    let e = t.submit(7, &steps(7..9)).unwrap_err();
    assert!(e_cita(&e, "faltam os de 5 a 6"), "{e}");
    let mut more = vec![lost(5), lost(6)];
    more.extend(steps(7..18));
    drop(t.submit(5, &more).unwrap());
    // O bloco termina no meio de outro buraco, e o seguinte sabe disso.
    drop(t.submit(18, &[lost(18)]).unwrap());
    b.ingest.flush();
    drop(t.submit(19, &steps(19..20)).unwrap());
    b.ingest.flush();
    let track = c.track(b.epoch);
    let snap = b.store.snapshot();
    assert_eq!(snap.gaps_in(track, 0..20), vec![5..7, 18..19]);
    let last = *snap.block_at(track, 19).unwrap();
    assert!(b.store.open(&last.block).entries()[0].gap_before());

    // Quem reabre a trilha depois de um buraco também sabe.
    drop(t.submit(20, &[lost(20)]).unwrap());
    b.ingest.flush();
    drop(t);
    let w = b.ingest.writer(c.trajectory).unwrap();
    let t = w.track(&b.spec()).unwrap();
    drop(t.submit(21, &steps(21..22)).unwrap());
    b.ingest.flush();
    let snap = b.store.snapshot();
    let last = *snap.block_at(track, 21).unwrap();
    assert!(b.store.open(&last.block).entries()[0].gap_before());
}

#[test]
fn pedido_com_um_passo_errado_nao_entra() {
    let b = Bank::new(IngestConfig::default());
    let (_, t) = b.track("a");
    type Spoil = fn(&mut StepInput);
    let cases: [(Spoil, &str); 7] = [
        (|s| s.patches[3] = 0xff, "JEPA_E_NON_FINITE"),
        (|s| s.patches.truncate(5), "JEPA_E_INVALID"),
        (|s| s.patches.clear(), "JEPA_E_INVALID"),
        (|s| s.absent = vec![false; 3], "JEPA_E_INVALID"),
        (|s| s.action_in = Some(vec![1.0]), "JEPA_E_INVALID"),
        (|s| s.proprio = Some(vec![]), "JEPA_E_INVALID"),
        (|s| s.summary = Some(vec![0; 3]), "JEPA_E_INVALID"),
    ];
    for (spoil, code) in cases {
        let mut all = steps(0..3);
        spoil(&mut all[2]);
        if code == "JEPA_E_NON_FINITE" {
            all[2].patches[2] = 0x80;
        }
        let e = t.submit(0, &all).unwrap_err();
        assert_eq!(e.code(), code, "{e}");
        assert!(e_cita(&e, "passo 2"), "{e}");
        assert_eq!(t.next_step(), 0);
    }
    assert!(t.submit(0, &[]).is_err());
    assert!(t.submit(u32::MAX, &steps(0..1)).is_err());
    assert_eq!(b.ingest.status().queued_bytes, 0);
}

#[test]
fn nao_finito_vira_ausente_so_se_a_fonte_pediu() {
    let b = Bank::new(IngestConfig::default());
    let c = b.store.camera("a");
    let w = b.ingest.writer(c.trajectory).unwrap();
    let spec = TrackSpec {
        non_finite: NonFinite::MarkAbsent,
        ..b.spec()
    };
    let t = w.track(&spec).unwrap();
    let mut bad = step(0);
    bad.patches[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    drop(t.submit(0, &[bad.clone()]).unwrap());
    b.ingest.flush();
    let snap = b.store.snapshot();
    assert_eq!(snap.block_at(c.track(b.epoch), 0).unwrap().non_finite, 1);
    // O reenvio do mesmo passo, com o mesmo NaN, é o mesmo passo.
    assert!(t.submit(0, &[bad]).unwrap().poll().unwrap().is_ok());
    assert!(t.submit(0, &steps(0..1)).is_err());
}

#[test]
fn jepa_0001_r6_o_escritor_substituido_e_recusado() {
    let b = Bank::new(IngestConfig::default());
    let (c, old) = b.track("a");
    drop(old.submit(0, &steps(0..16)).unwrap());
    b.ingest.flush();
    let late = old.submit(16, &steps(16..32)).unwrap();

    // Outro assume, com passos do primeiro ainda na fila.
    let w = b.ingest.writer(c.trajectory).unwrap();
    let new = w.track(&b.spec()).unwrap();
    assert_eq!(new.next_step(), 16);
    let mine = new.submit(16, &steps(16..20)).unwrap();
    b.ingest.flush();
    let fenced = |e: Error| assert_eq!(e.code(), "JEPA_E_FENCED", "{e}");
    fenced(late.poll().unwrap().unwrap_err());
    fenced(old.submit(16, &steps(16..17)).unwrap_err());
    assert!(mine.poll().unwrap().is_ok());
    assert_eq!(b.stored(c.track(b.epoch)), (0..20).collect::<Vec<i64>>());
    assert_eq!(b.ingest.status().queued_bytes, 0);
}

/// Com passos ainda na fila, a trajetória é apagada: nada mais dela entra, quem
/// gravava fica sabendo, e a fila das outras segue.
#[test]
fn apagar_esvazia_a_fila_da_trajetoria() {
    for forget in [true, false] {
        let b = Bank::new(IngestConfig::default());
        let ((c, gone), (d, stays)) = (b.track("a"), b.track("b"));
        drop(gone.submit(0, &steps(0..16)).unwrap());
        b.ingest.flush();
        // Um bloco já fechado e um ainda aberto.
        let late = gone.submit(16, &steps(16..40)).unwrap();
        let other = stays.submit(0, &steps(0..5)).unwrap();
        b.store.erase(c.trajectory);
        let shredded = |e: Error| assert_eq!(e.code(), "JEPA_E_SHREDDED", "{e}");
        if forget {
            // Sem esperar a próxima gravação.
            b.ingest.forget(c.trajectory);
            shredded(late.poll().unwrap().unwrap_err());
            shredded(gone.submit(16, &steps(16..17)).unwrap_err());
        }
        b.ingest.flush();
        shredded(late.poll().unwrap().unwrap_err());
        shredded(gone.submit(16, &steps(16..17)).unwrap_err());
        shredded(b.ingest.writer(c.trajectory).unwrap_err());
        assert!(other.poll().unwrap().is_ok());
        assert_eq!(b.stored(d.track(b.epoch)), (0..5).collect::<Vec<i64>>());
        assert_eq!(b.stored(c.track(b.epoch)), Vec::<i64>::new());
        let status = b.ingest.status();
        assert_eq!((status.queued_bytes, status.failed_steps), (0, 24));
        b.store.check_rebuild();
    }
}

#[test]
fn falha_do_disco_volta_para_quem_mandou() {
    let b = Bank::new(IngestConfig::default());
    let (c, t) = b.track("a");
    drop(t.submit(0, &steps(0..16)).unwrap());
    b.ingest.flush();
    let a = t.submit(16, &steps(16..40)).unwrap();
    let full = Error::Io {
        what: "gravar".into(),
        kind: std::io::ErrorKind::StorageFull,
        detail: "sem espaço".into(),
    };
    b.store.fail_next(full.clone());
    b.pass_ms(50);
    b.ingest.pump();
    assert_eq!(a.poll().unwrap().unwrap_err(), full);
    let s = b.ingest.status();
    assert_eq!((s.failed_steps, s.queued_bytes), (24, 0));
    // A trilha voltou para o que está no disco, e o reenvio passa.
    assert_eq!(t.next_step(), 16);
    let a = t.submit(16, &steps(16..40)).unwrap();
    b.ingest.flush();
    assert!(a.poll().unwrap().is_ok());

    // Banco que só lê não aceita mais, e quem reenvia o que já está no disco
    // continua sendo atendido.
    drop(t.submit(40, &steps(40..41)).unwrap());
    b.store.fail_next(Error::ReadOnly("fsync falhou".into()));
    b.ingest.flush();
    let e = t.submit(40, &steps(40..41)).unwrap_err();
    assert_eq!(e.code(), "JEPA_E_READ_ONLY");
    assert!(t
        .submit(30, &steps(30..40))
        .unwrap()
        .poll()
        .unwrap()
        .is_ok());
    assert_eq!(b.stored(c.track(b.epoch)), (0..40).collect::<Vec<i64>>());
}

/// O bloco que não fecha, no meio de um pedido: os passos que faltavam não podem
/// tomar o número dos que se perderam, e quem mandou tem de saber.
#[test]
fn jepa_0001_r1_bloco_que_nao_fecha_devolve_o_pedido_inteiro() {
    for (sent, fail_at) in [(40, 0), (40, 20), (16, 0), (33, 1)] {
        let b = Bank::new(IngestConfig::default());
        let seal = Arc::new(FailingSeal::default());
        seal.left.store(-1, std::sync::atomic::Ordering::SeqCst);
        *b.store.seal.lock().unwrap() = Some(seal.clone());
        let (c, t) = b.track("a");
        seal.left
            .store(fail_at, std::sync::atomic::Ordering::SeqCst);
        let e = t.submit(0, &steps(0..sent)).unwrap_err();
        assert_eq!(e.code(), "JEPA_E_IO", "{e}");
        b.ingest.flush();
        assert_eq!((t.next_step(), t.durable_step()), (0, 0));
        let s = b.ingest.status();
        assert_eq!((s.queued_bytes, s.ready_blocks), (0, 0), "{s:?}");

        let again = t.submit(0, &steps(0..sent)).unwrap();
        b.ingest.flush();
        assert_eq!(again.poll().unwrap().unwrap().steps, 0..sent);
        let snap = b.store.snapshot();
        let mut next = 0;
        for k in snap.blocks_in(c.track(b.epoch), 0..u32::MAX) {
            assert_eq!(k.block.first_step, next);
            // O instante de captura do teste é o número do passo.
            assert_eq!(k.block.min_ts_capture_us, i64::from(next));
            next += u32::from(k.block.step_count);
        }
        assert_eq!(next, sent);
    }
}

/// A espera entre commits é de quem configura, e pode passar do teto do aviso.
#[test]
fn fila_cheia_com_espera_longa_entre_commits() {
    let b = Bank::new(IngestConfig {
        queue_max_bytes: 3000,
        commit_interval_ms: 8_000,
        ..IngestConfig::default()
    });
    let (_, t) = b.track("a");
    let mut n = 0;
    let wait = loop {
        match t.submit(n, &steps(n..n + 1)) {
            Ok(k) => drop(k),
            Err(Error::Busy { retry_after_ms }) => break retry_after_ms,
            Err(e) => panic!("{e}"),
        }
        n += 1;
    };
    assert!((1..=8_000).contains(&wait), "{wait}");
}

#[test]
fn fechar_a_trilha_nao_perde_o_que_foi_aceito() {
    let b = Bank::new(IngestConfig::default());
    let (c, t) = b.track("a");
    let a = t.submit(0, &steps(0..3)).unwrap();
    drop(t);
    // Sem esperar os 200 ms do bloco, porque não virá mais nada, nem os 50 ms do
    // grupo, porque não há mais ninguém.
    assert_eq!(b.ingest.pump(), None);
    assert!(a.poll().unwrap().is_ok());
    assert_eq!(b.stored(c.track(b.epoch)), [0, 1, 2]);
}

/// Quem está sozinho não espera companhia; com outro bloco se enchendo, espera.
#[test]
fn o_grupo_so_espera_se_houver_por_quem() {
    let b = Bank::new(IngestConfig::default());
    let (_, t) = b.track("a");
    let (_, outra) = b.track("b");
    let a = t.submit(0, &steps(0..16)).unwrap();
    assert_eq!(b.ingest.pump(), None);
    assert!(a.poll().unwrap().is_ok());

    drop(outra.submit(0, &steps(0..1)).unwrap());
    let a = t.submit(16, &steps(16..32)).unwrap();
    assert_eq!(b.ingest.pump(), Some(Duration::from_millis(50)));
    assert!(a.poll().is_none());
    // O outro acabou antes do prazo, e os dois vão juntos.
    drop(outra);
    let before = b.store.log_len();
    assert_eq!(b.ingest.pump(), None);
    assert!(a.poll().unwrap().is_ok());
    assert_eq!(b.store.log_len(), before + 1);
}

#[test]
fn pesos_de_outro_modelo_nao_abrem_a_trilha() {
    let b = Bank::new(IngestConfig::default());
    let c = b.store.camera("a");
    let w = b.ingest.writer(c.trajectory).unwrap();
    let spec = TrackSpec {
        weights_sha256: [2; 32],
        ..b.spec()
    };
    let e = w.track(&spec).unwrap_err();
    assert_eq!(e.code(), "JEPA_E_SPACE_MISMATCH", "{e}");
    let e = w.track(&TrackSpec::new(b.epoch, Role::Target, WEIGHTS));
    assert_eq!(e.unwrap_err().code(), "JEPA_E_INVALID");
}

/// Um encoder novo no meio de uma gravação: a trilha nova continua de onde a
/// outra parou, e cada passo diz de que modelo veio.
#[test]
fn troca_de_epoca_ao_vivo() {
    let b = Bank::new(IngestConfig::default());
    let second = active(&b.store, 2);
    let c = b.store.camera("a");
    let w = b.ingest.writer(c.trajectory).unwrap();
    let one = w.track(&b.spec()).unwrap();
    drop(one.submit(0, &steps(0..21)).unwrap());
    let spec = TrackSpec::new(second, Role::Shared, [2; 32]);
    let two = w.track(&spec).unwrap();
    assert_eq!(two.next_step(), 21);
    drop(two.submit(21, &steps(21..30)).unwrap());
    b.ingest.flush();
    assert_eq!(b.stored(c.track(b.epoch)), (0..21).collect::<Vec<i64>>());
    assert_eq!(b.stored(c.track(second)), (21..30).collect::<Vec<i64>>());
    let snap = b.store.snapshot();
    assert_eq!(snap.trajectory(c.trajectory).unwrap().next_step, 30);

    // Recodificar o começo com o modelo novo é outra trilha, que diz onde começa.
    let old = b.store.camera("b");
    let w = b.ingest.writer(old.trajectory).unwrap();
    drop(w.track(&b.spec()).unwrap().submit(0, &steps(0..9)).unwrap());
    let far = TrackSpec {
        start: Some(10),
        ..spec.clone()
    };
    assert!(w.track(&far).is_err());
    let again = TrackSpec {
        start: Some(0),
        ..spec
    };
    let t = w.track(&again).unwrap();
    drop(t.submit(0, &steps(0..9)).unwrap());
    b.ingest.flush();
    assert_eq!(b.stored(old.track(second)), (0..9).collect::<Vec<i64>>());
}

/// Pedidos ao acaso contra um modelo de três linhas: o que foi confirmado está lá,
/// uma vez e na ordem; todo pedido aceito tem resposta; e a fila esvazia.
#[test]
fn ao_acaso() {
    for seed in 0..40 {
        let mut rng = Rng::new(seed);
        let b = Bank::new(IngestConfig {
            queue_max_bytes: 30_000,
            max_block_steps: 1 + rng.below(20) as u32,
            max_block_bytes: 600 + rng.below(6000),
            max_group_bytes: 2000 + rng.below(20_000),
            ..IngestConfig::default()
        });
        let c = b.store.camera("a");
        let open = || {
            let w = b.ingest.writer(c.trajectory).unwrap();
            w.track(&b.spec()).unwrap()
        };
        let mut t = open();
        let mut tickets: Vec<(u32, Ticket)> = Vec::new();
        let mut confirmed = 0;
        for _ in 0..300 {
            match rng.below(12) {
                0..=5 => {
                    let next = t.next_step();
                    let first = next.saturating_sub(rng.below(30) as u32 * rng.below(2) as u32);
                    let end = first + 1 + rng.below(25) as u32;
                    match t.submit(first, &steps(first..end)) {
                        Ok(k) => tickets.push((end, k)),
                        Err(Error::Busy { .. }) => assert_eq!(t.next_step(), next),
                        Err(e) => panic!("{seed}: {e}"),
                    }
                }
                6 if t.next_step() > 0 => {
                    let at = rng.below(t.next_step() as u64) as u32;
                    let mut s = step(at);
                    s.ts_capture_us = -1;
                    assert_eq!(t.submit(at, &[s]).unwrap_err().code(), "JEPA_E_CONFLICT");
                }
                7 if rng.chance(0.3) => b.store.fail_next(Error::Io {
                    what: "gravar".into(),
                    kind: std::io::ErrorKind::Other,
                    detail: String::new(),
                }),
                8 if rng.chance(0.3) => t = open(),
                9 if rng.chance(0.2) => b.ingest.flush(),
                _ => {
                    b.pass_ms(rng.below(80));
                    b.ingest.pump();
                }
            }
            assert!(t.durable_step() >= confirmed);
            confirmed = t.durable_step();
            assert!(b.ingest.status().queued_bytes <= 30_000);
        }
        b.ingest.close();
        b.ingest.flush();
        let stored = b.stored(c.track(b.epoch));
        assert_eq!(stored, (0..stored.len() as i64).collect::<Vec<_>>());
        for (end, k) in tickets {
            if k.poll().expect("todo pedido aceito tem resposta").is_ok() {
                assert!(end as usize <= stored.len(), "{seed}");
            }
        }
        let s = b.ingest.status();
        assert_eq!((s.queued_bytes, s.ready_blocks), (0, 0), "{seed}");
        assert_eq!(s.committed_steps, stored.len() as u64);
        b.store.check_rebuild();
    }
}

/// Com linhas de execução de verdade e uma fila pequena de propósito.
#[test]
fn jepa_0009_r4_oito_cameras_ao_mesmo_tempo_e_nada_se_perde() {
    let b = Bank::new(IngestConfig {
        queue_max_bytes: 60_000,
        max_block_delay_ms: 2,
        commit_interval_ms: 1,
        ..IngestConfig::default()
    });
    let mut env = b.machine.env();
    env.clock = jepa_types::io::Env::os().clock;
    let ingest = Ingest::new(b.store.clone(), env, b.ingest.config().clone()).unwrap();
    let worker = IngestWorker::start(ingest.clone()).unwrap();
    let cameras: Vec<Camera> = (0..8).map(|i| b.store.camera(&format!("{i}"))).collect();
    std::thread::scope(|s| {
        for c in &cameras {
            let (ingest, spec) = (ingest.clone(), b.spec());
            s.spawn(move || {
                let w = ingest.writer(c.trajectory).unwrap();
                let t = w.track(&spec).unwrap();
                let mut last = None;
                for first in (0..800).step_by(20) {
                    let all = steps(first..first + 20);
                    last = Some(loop {
                        match t.submit(first, &all) {
                            Ok(k) => break k,
                            Err(Error::Busy { retry_after_ms }) => {
                                std::thread::sleep(Duration::from_millis(retry_after_ms));
                            }
                            Err(e) => panic!("{e}"),
                        }
                    });
                }
                let ack = last.unwrap().wait(Duration::from_secs(30)).unwrap();
                assert_eq!(ack.unwrap().steps, 780..800);
            });
        }
    });
    worker.close();
    for c in &cameras {
        assert_eq!(b.stored(c.track(b.epoch)), (0..800).collect::<Vec<i64>>());
    }
    let s = ingest.status();
    assert_eq!((s.queued_bytes, s.committed_steps), (0, 6400), "{s:?}");
    b.store.check_rebuild();
}
