//! A porta Arrow Flight. Aqui só se confere quem chama, se respeitam os tetos e se
//! traduz; o trabalho está em [`crate::db`].

use crate::api::{self, parse};
use crate::arrow::{arrow_error, batch_to_steps, list_len, step_schema_with, Shape};
use crate::auth::Auth;
use crate::db::{Database, Reading, Replaying};
use crate::search::{Found, Search};
use crate::wire::{Direct, Encoder, Parts};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt32Type, UInt64Type};
use arrow_array::{Array, RecordBatch};
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_server::{FlightService, FlightServiceServer};
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightInfo,
    HandshakeRequest, HandshakeResponse, PollInfo, PutResult, Result as FlightResult, SchemaResult,
    Ticket,
};
use arrow_schema::{ArrowError, SchemaRef};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use jepa_catalog::Signal;
use jepa_ingest::{Ticket as Promise, TrackWriter};
use jepa_types::{Error, Role, StepInput};
use serde_json::{json, Value};
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use tonic::transport::server::TcpIncoming;
use tonic::transport::{Identity, Server, ServerTlsConfig};
use tonic::{Code, Request, Response, Status, Streaming};

/// Mensagem que o servidor tenta montar. Menor que o teto, de propósito: o primeiro
/// pedaço sai mais cedo, e a memória de uma mensagem serve à seguinte ainda quente.
const READ_MESSAGE: usize = 16 << 20;

/// Passos no conjunto de referência de uma época.
const MAX_REFERENCE_STEPS: usize = 4096;

/// Parâmetros `server.*` da SPEC-009.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerOptions {
    pub max_message_bytes: usize,
    pub max_calls: usize,
    /// Lotes prontos antes de o cliente ler.
    pub stream_buffer: usize,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            max_message_bytes: 64 << 20,
            max_calls: 64,
            stream_buffer: 2,
        }
    }
}

/// Certificado e chave, em PEM.
#[derive(Clone)]
pub struct Tls {
    pub certificate: Vec<u8>,
    pub key: Vec<u8>,
}

impl std::fmt::Debug for Tls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Tls(..)")
    }
}

/// O erro como vai na rede: o código do JEPADB começa o texto, e o do gRPC serve
/// para quem só conhece gRPC.
pub fn status(e: &Error) -> Status {
    let code = match e {
        Error::Invalid(_) | Error::NonFinite(_) | Error::SpaceMismatch(_) => Code::InvalidArgument,
        Error::NotFound(_) | Error::Shredded(_) => Code::NotFound,
        Error::Busy { .. } => Code::Unavailable,
        Error::TooLarge { .. } => Code::OutOfRange,
        Error::Conflict(_) => Code::AlreadyExists,
        Error::Fenced { .. } => Code::Aborted,
        Error::Unsupported(_) => Code::Unimplemented,
        Error::Stale { .. }
        | Error::ReadOnly(_)
        | Error::Locked(_)
        | Error::KeyMissing(_)
        | Error::ReconMismatch(_) => Code::FailedPrecondition,
        Error::Corrupt(_) | Error::Format(_) => Code::DataLoss,
        Error::Io { .. } => Code::Internal,
    };
    Status::new(code, e.to_string())
}

/// Um erro no que o cliente mandou, com o código do JEPADB na frente.
fn incoming(e: FlightError) -> Status {
    match e {
        FlightError::Tonic(s) if s.code() == Code::OutOfRange => Status::new(
            Code::OutOfRange,
            format!("JEPA_E_TOO_LARGE: {}", s.message()),
        ),
        FlightError::Tonic(s) => *s,
        e => status(&Error::Invalid(format!("Arrow: {e}"))),
    }
}

type Reply<T> = Result<Response<T>, Status>;
/// Mensagens já prontas para a rede.
type Answer = BoxStream<'static, Result<Parts, Status>>;

#[derive(Debug, Clone)]
pub struct JepaFlight {
    db: Arc<Database>,
    auth: Auth,
    options: ServerOptions,
    calls: Arc<Semaphore>,
}

impl JepaFlight {
    pub fn new(db: Arc<Database>, auth: Auth, options: ServerOptions) -> Self {
        Self {
            db,
            auth,
            options,
            calls: Arc::new(Semaphore::new(options.max_calls.max(1))),
        }
    }

    /// Confere a senha e reserva uma vaga. A vaga vale até a resposta terminar.
    fn admit<T>(&self, r: &Request<T>) -> Result<OwnedSemaphorePermit, Status> {
        let header = r.metadata().get("authorization");
        if !self.auth.allows(header.map(|h| h.as_bytes())) {
            return Err(Status::unauthenticated(
                "JEPA_E_AUTH: falta a senha de acesso, ou ela não é a deste banco",
            ));
        }
        self.calls
            .clone()
            .try_acquire_owned()
            .map_err(|_| status(&Error::Busy { retry_after_ms: 50 }))
    }

    /// Roda no banco, fora das linhas que atendem a rede.
    async fn run<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Database) -> jepa_types::Result<T> + Send + 'static,
    ) -> Result<T, Status> {
        let db = self.db.clone();
        match tokio::task::spawn_blocking(move || f(&db)).await {
            Ok(r) => r.map_err(|e| status(&e)),
            Err(_) => Err(Status::internal(
                "JEPA_E_IO: a ordem parou no meio por um defeito do servidor",
            )),
        }
    }

    async fn action(&self, name: &str, body: &[u8]) -> Result<Value, Status> {
        fn order<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, Status> {
            parse(body).map_err(|e| status(&e))
        }
        match name {
            "register_epoch" => {
                let o = order(body)?;
                self.run(move |db| db.register_epoch(o)).await
            }
            "approve_epoch" => {
                let o = order(body)?;
                self.run(move |db| db.approve_epoch(&o)).await
            }
            "register_bundle" => {
                let o = order(body)?;
                self.run(move |db| db.register_bundle(&o)).await
            }
            "open_trajectory" => {
                let o = order(body)?;
                self.run(move |db| db.open_trajectory(&o)).await
            }
            "close_trajectory" => {
                let o = order(body)?;
                self.run(move |db| db.close_trajectory(o)).await
            }
            "erase_trajectory" => {
                let o = order(body)?;
                self.run(move |db| db.erase_trajectory(&o)).await
            }
            "trained_on" => {
                let o = order(body)?;
                self.run(move |db| db.trained_on(&o)).await
            }
            "set_health" => {
                let o = order(body)?;
                self.run(move |db| db.set_health(&o)).await
            }
            "status" => {
                let _: api::Empty = order(body)?;
                self.run(|db| Ok(db.status())).await
            }
            "verify" => {
                let _: api::Empty = order(body)?;
                self.run(|db| db.verify().map(|r| verify_json(&r))).await
            }
            "backup" => {
                let o = order(body)?;
                self.run(move |db| db.backup(&o)).await
            }
            other => Err(status(&Error::Unsupported(format!(
                "ordem {other}; as que existem são {}",
                ACTIONS.map(|a| a.0).join(", ")
            )))),
        }
    }

    /// Recebe lotes até o cliente terminar. Cada um é confirmado no disco antes de
    /// a resposta dele sair.
    async fn receive(
        &self,
        op: &str,
        body: Vec<u8>,
        mut batches: FlightRecordBatchStream,
        out: &mpsc::Sender<Result<PutResult, Status>>,
    ) -> Result<(), Status> {
        let order = |e: Error| status(&e);
        match op {
            "append" => {
                self.append(parse(&body).map_err(order)?, batches, out)
                    .await
            }
            "annotate" => {
                let o: Arc<api::Annotate> = Arc::new(parse(&body).map_err(order)?);
                while let Some(b) = batches.try_next().await.map_err(incoming)? {
                    let o = o.clone();
                    let done = self
                        .run(move |db| db.annotate(&o, signal_rows(&b)?))
                        .await?;
                    let _ = out.send(Ok(put_result(&done))).await;
                }
                Ok(())
            }
            "check_epoch" => {
                let o: api::CheckEpoch = parse(&body).map_err(order)?;
                let mut steps: Vec<StepInput> = Vec::new();
                while let Some(b) = batches.try_next().await.map_err(incoming)? {
                    if steps.len() + b.num_rows() > MAX_REFERENCE_STEPS {
                        return Err(status(&Error::too_large(
                            "passos no conjunto de referência",
                            (steps.len() + b.num_rows()) as u64,
                            MAX_REFERENCE_STEPS as u64,
                        )));
                    }
                    let shape = self.db.shape(o.epoch, 0, 0).map_err(order)?;
                    let more = batch_to_steps(&shape, &b).map_err(order)?;
                    steps.extend(more.into_iter().map(|(_, s)| s));
                }
                let done = self
                    .run(move |db| {
                        let s = db.engine().snapshot();
                        let e = s.epoch_or(jepa_types::EpochId(o.epoch))?;
                        let role: Role = api::role(o.role.as_deref(), o.epoch, e.possible_roles())?;
                        db.check_epoch(o.epoch, &[(role, steps)])
                    })
                    .await?;
                let _ = out.send(Ok(put_result(&done))).await;
                Ok(())
            }
            other => Err(status(&Error::Unsupported(format!(
                "gravação {other}; as que existem são append, annotate, check_epoch"
            )))),
        }
    }

    /// Recebe passos enquanto confirma os anteriores. Cada resposta sai só com os
    /// passos dela no disco.
    async fn append(
        &self,
        o: api::Append,
        mut batches: FlightRecordBatchStream,
        out: &mpsc::Sender<Result<PutResult, Status>>,
    ) -> Result<(), Status> {
        let (accepted, mut waiting) = mpsc::channel::<Promise>(64);
        let o = Arc::new(o);
        let receive = async {
            let accepted = accepted;
            let mut track: Option<Arc<(TrackWriter, Shape)>> = None;
            while let Some(b) = batches.try_next().await.map_err(incoming)? {
                let (o, open) = (o.clone(), track.take());
                let (t, ticket) = self
                    .run(move |db| {
                        let schema = b.schema_ref();
                        let shape = db.shape(
                            o.epoch,
                            list_len(schema, "action_in")?,
                            list_len(schema, "proprio")?,
                        )?;
                        let steps = batch_to_steps(&shape, &b)?;
                        let first = steps.first().map_or(0, |s| s.0);
                        let t = match open {
                            Some(t) if t.1 == shape => t,
                            _ => Arc::new((db.open_track(&o, &shape, first)?, shape)),
                        };
                        let ticket = db.submit(&t.0, steps)?;
                        Ok((t, ticket))
                    })
                    .await?;
                track = Some(t);
                // Uma gravação falhou: não adianta receber mais.
                if accepted.send(ticket).await.is_err() {
                    break;
                }
            }
            // Largar a trilha fecha o último bloco sem esperar o prazo dele.
            Ok(())
        };
        let confirm = async {
            let mut last = None;
            while let Some(t) = waiting.recv().await {
                let ack = match self.run(move |db| db.wait(&t)).await {
                    Ok(ack) => ack,
                    Err(e) => {
                        waiting.close();
                        return Err(e);
                    }
                };
                let reply = put_result(&json!({"next_step": ack.steps.end, "lsn": ack.lsn.0}));
                // A confirmação diz até onde foi, então perder uma não faz falta.
                // Esperar por um cliente que só lê no fim travaria os dois.
                last = match out.try_send(Ok(reply)) {
                    Err(mpsc::error::TrySendError::Full(r)) => Some(r),
                    _ => None,
                };
            }
            if let Some(r) = last {
                let _ = out.send(r).await;
            }
            Ok(())
        };
        // Um erro no que chegou só é dito depois de confirmar o que veio antes. Um erro
        // na gravação é dito na hora: o cliente pode estar calado, à espera dele.
        let (received, ()): (Result<(), Status>, ()) =
            tokio::try_join!(async { Ok(receive.await) }, confirm)?;
        received
    }

    /// Manda os lotes que `make` produz, um por um, numa linha própria. O canal é
    /// curto: com o cliente lento, ela espera, e a memória não cresce.
    fn send(
        &self,
        permit: OwnedSemaphorePermit,
        schema: SchemaRef,
        mut make: impl FnMut(&Database) -> jepa_types::Result<Option<Vec<RecordBatch>>> + Send + 'static,
    ) -> Answer {
        let (tx, rx) = mpsc::channel(self.options.stream_buffer.max(1));
        let db = self.db.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut run = || -> Result<(), Option<Status>> {
                let bad = |e: ArrowError| Some(status(&arrow_error(e)));
                // `None` no erro: o cliente foi embora.
                let send = |m| tx.blocking_send(Ok(m)).map_err(|_| None);
                let (mut encoder, first) = Encoder::new(&schema).map_err(bad)?;
                send(first)?;
                while let Some(batches) = make(&db).map_err(|e| Some(status(&e)))? {
                    for b in batches {
                        encoder
                            .encode(&b)
                            .map_err(bad)?
                            .into_iter()
                            .try_for_each(send)?;
                    }
                }
                Ok(())
            };
            if let Err(Some(e)) = run() {
                let _ = tx.blocking_send(Err(e));
            }
        });
        ReceiverStream::new(rx).boxed()
    }

    /// O `DoGet`: as leituras que devolvem tensores.
    pub(crate) async fn get(&self, r: Request<Ticket>) -> Result<Answer, Status> {
        let permit = self.admit(&r)?;
        let (op, body) = api::operation(&r.into_inner().ticket).map_err(|e| status(&e))?;
        Ok(match op.as_str() {
            "read" => {
                let o: api::Read = parse(&body).map_err(|e| status(&e))?;
                let r = self.run(move |db| db.read(&o)).await?;
                self.send_steps(permit, r)
            }
            "replay" => {
                let o: api::Replay = parse(&body).map_err(|e| status(&e))?;
                let r = self.run(move |db| db.replay(&o)).await?;
                self.send_windows(permit, r)?
            }
            "search" => {
                let o: Search = parse(&body).map_err(|e| status(&e))?;
                let r = self.run(move |db| db.search(&o)).await?;
                self.send_found(permit, r)?
            }
            other => {
                return Err(status(&Error::Unsupported(format!(
                    "leitura {other}; as que existem são read, replay, search"
                ))))
            }
        })
    }

    fn send_steps(&self, permit: OwnedSemaphorePermit, r: Reading) -> Answer {
        let schema = step_schema_with(&r.shape, r.patches(), r.metadata().into_iter().collect());
        let size = READ_MESSAGE.min(self.options.max_message_bytes);
        let per_message = (size / r.shape.step_bytes()).max(1) as u32;
        let mut at = r.steps.start;
        let s = schema.clone();
        self.send(permit, schema, move |db| {
            if at >= r.steps.end {
                return Ok(None);
            }
            let part = at..(at.saturating_add(per_message)).min(r.steps.end);
            at = part.end;
            db.read_message(&r, part, &s).map(|b| Some(vec![b]))
        })
    }

    /// Quantas linhas deste tamanho cabem em uma mensagem.
    fn rows_per_message(&self, row: usize) -> Result<usize, Status> {
        let max = self.options.max_message_bytes;
        if row > max {
            let e = Error::too_large("bytes em uma sequência de passos", row as u64, max as u64);
            return Err(status(&e));
        }
        Ok((READ_MESSAGE.min(max) / row).max(1))
    }

    fn send_found(&self, permit: OwnedSemaphorePermit, mut r: Found) -> Result<Answer, Status> {
        let per_message = self.rows_per_message(r.schema.row_bytes())?;
        let schema = r.schema.schema().clone();
        Ok(self.send(permit, schema, move |db| {
            db.next_found_messages(&mut r, per_message)
        }))
    }

    fn send_windows(
        &self,
        permit: OwnedSemaphorePermit,
        mut r: Replaying,
    ) -> Result<Answer, Status> {
        let per_message = self.rows_per_message(r.schema.row_bytes())?;
        let schema = r.schema.schema().clone();
        Ok(self.send(permit, schema, move |db| {
            db.next_messages(&mut r, per_message)
        }))
    }
}

/// As ordens do `DoAction`, e o que cada uma faz.
const ACTIONS: [(&str, &str); 11] = [
    (
        "register_epoch",
        "Registra a época pelo hash dos pesos, ou acha a que já existe",
    ),
    (
        "approve_epoch",
        "Uma pessoa responde pela época, sem conjunto de referência",
    ),
    (
        "register_bundle",
        "Registra o preditor e o crítico que dão as medidas",
    ),
    (
        "open_trajectory",
        "Abre ou retoma uma trajetória e assume a escrita",
    ),
    (
        "close_trajectory",
        "Fecha a trajetória: não entram mais passos",
    ),
    (
        "erase_trajectory",
        "Apaga uma trajetória para sempre, com a chave dela",
    ),
    (
        "trained_on",
        "Que lotes de treino levaram uma trajetória, mesmo já apagada",
    ),
    ("set_health", "Muda a saúde de um trecho à mão"),
    (
        "status",
        "O que há no banco, e o que o vigia ainda não olhou",
    ),
    (
        "verify",
        "Confere log, catálogo e todos os blocos, sem mudar nada",
    ),
    (
        "backup",
        "Copia o banco inteiro para uma pasta desta máquina, sem parar quem grava",
    ),
];

fn put_result(v: &Value) -> PutResult {
    PutResult {
        app_metadata: v.to_string().into(),
    }
}

pub fn verify_json(r: &jepa_engine::VerifyReport) -> Value {
    json!({
        "ok": r.is_ok(),
        "lsn": r.lsn.0,
        "records": r.records,
        "checkpoints": r.checkpoints,
        "shards": r.shards,
        "blocks": r.blocks,
        "block_bytes": r.block_bytes,
        "steps": r.steps,
        "keys": r.keys,
        "problems": r.problems.iter().map(ToString::to_string).collect::<Vec<_>>(),
    })
}

/// As medidas de um lote: trajetória, passo e o que se mediu. Nulo ou coluna que
/// não veio quer dizer "não medido".
fn signal_rows(b: &RecordBatch) -> jepa_types::Result<Vec<(u64, u32, Signal)>> {
    const NAMES: [&str; 4] = ["surprise", "uncertainty", "gain", "cost"];
    let invalid = |s: String| Error::Invalid(s);
    for f in b.schema_ref().fields() {
        let n = f.name().as_str();
        if !NAMES.contains(&n) && n != "trajectory" && n != "step_index" {
            return Err(invalid(format!("coluna desconhecida: {n}")));
        }
    }
    let trajectory = b
        .column_by_name("trajectory")
        .and_then(|c| c.as_primitive_opt::<UInt64Type>())
        .ok_or_else(|| invalid("falta a coluna trajectory (UInt64)".into()))?;
    let step = b
        .column_by_name("step_index")
        .and_then(|c| c.as_primitive_opt::<UInt32Type>())
        .ok_or_else(|| invalid("falta a coluna step_index (UInt32)".into()))?;
    if trajectory.null_count() + step.null_count() > 0 {
        return Err(invalid(
            "trajectory e step_index não podem ser nulos".into(),
        ));
    }
    let columns = NAMES
        .iter()
        .map(|n| match b.column_by_name(n) {
            None => Ok(None),
            Some(c) => c
                .as_primitive_opt::<Float32Type>()
                .map(Some)
                .ok_or_else(|| invalid(format!("coluna {n}: esperava Float32"))),
        })
        .collect::<jepa_types::Result<Vec<_>>>()?;
    Ok((0..b.num_rows())
        .map(|i| {
            let at = |k: usize| match columns[k] {
                Some(c) if c.is_valid(i) => c.value(i),
                _ => f32::NAN,
            };
            let s = Signal {
                surprise: at(0),
                uncertainty: at(1),
                gain: at(2),
                cost: at(3),
            };
            (trajectory.value(i), step.value(i), s)
        })
        .collect())
}

fn unsupported<T>(what: &str) -> Reply<T> {
    Err(status(&Error::Unsupported(format!(
        "{what}: este servidor atende DoAction, DoPut e DoGet"
    ))))
}

#[tonic::async_trait]
impl FlightService for JepaFlight {
    type HandshakeStream = BoxStream<'static, Result<HandshakeResponse, Status>>;
    type ListFlightsStream = BoxStream<'static, Result<FlightInfo, Status>>;
    type DoGetStream = BoxStream<'static, Result<FlightData, Status>>;
    type DoPutStream = BoxStream<'static, Result<PutResult, Status>>;
    type DoActionStream = BoxStream<'static, Result<FlightResult, Status>>;
    type ListActionsStream = BoxStream<'static, Result<ActionType, Status>>;
    type DoExchangeStream = BoxStream<'static, Result<FlightData, Status>>;

    /// Nunca chega aqui: quem atende é [`crate::wire::Direct`], que não copia.
    async fn do_get(&self, _: Request<Ticket>) -> Reply<Self::DoGetStream> {
        Err(Status::unimplemented(
            "JEPA_E_UNSUPPORTED: DoGet sem wire::Direct",
        ))
    }

    async fn do_put(&self, r: Request<Streaming<FlightData>>) -> Reply<Self::DoPutStream> {
        let permit = self.admit(&r)?;
        let mut input = r.into_inner();
        let first = input
            .message()
            .await
            .map_err(|e| incoming(e.into()))?
            .ok_or_else(|| status(&Error::Invalid("gravação sem nenhuma mensagem".into())))?;
        let cmd = first
            .flight_descriptor
            .as_ref()
            .map(|d| d.cmd.clone())
            .unwrap_or_default();
        let (op, body) = api::operation(&cmd).map_err(|e| status(&e))?;
        let input = futures::stream::once(async { Ok(first) })
            .chain(input)
            .map_err(FlightError::from);
        let batches = FlightRecordBatchStream::new_from_flight_data(input);

        let (tx, rx) = mpsc::channel(64);
        let this = self.clone();
        tokio::spawn(async move {
            let _permit = permit;
            if let Err(e) = this.receive(&op, body, batches, &tx).await {
                let _ = tx.send(Err(e)).await;
            }
        });
        Ok(Response::new(ReceiverStream::new(rx).boxed()))
    }

    async fn do_action(&self, r: Request<Action>) -> Reply<Self::DoActionStream> {
        let _permit = self.admit(&r)?;
        let a = r.into_inner();
        let v = self.action(&a.r#type, &a.body).await?;
        let body = v.to_string().into();
        let one = futures::stream::once(async { Ok(FlightResult { body }) });
        Ok(Response::new(one.boxed()))
    }

    async fn list_actions(&self, r: Request<Empty>) -> Reply<Self::ListActionsStream> {
        let _permit = self.admit(&r)?;
        let all = ACTIONS.map(|(name, what)| {
            Ok(ActionType {
                r#type: name.into(),
                description: what.into(),
            })
        });
        Ok(Response::new(futures::stream::iter(all).boxed()))
    }

    async fn handshake(
        &self,
        _: Request<Streaming<HandshakeRequest>>,
    ) -> Reply<Self::HandshakeStream> {
        unsupported("handshake; a senha vai em authorization, em cada chamada")
    }

    async fn list_flights(&self, r: Request<Criteria>) -> Reply<Self::ListFlightsStream> {
        let _permit = self.admit(&r)?;
        unsupported("list_flights")
    }

    async fn get_flight_info(&self, r: Request<FlightDescriptor>) -> Reply<FlightInfo> {
        let _permit = self.admit(&r)?;
        unsupported("get_flight_info")
    }

    async fn poll_flight_info(&self, r: Request<FlightDescriptor>) -> Reply<PollInfo> {
        let _permit = self.admit(&r)?;
        unsupported("poll_flight_info")
    }

    async fn get_schema(&self, r: Request<FlightDescriptor>) -> Reply<SchemaResult> {
        let _permit = self.admit(&r)?;
        unsupported("get_schema")
    }

    async fn do_exchange(
        &self,
        r: Request<Streaming<FlightData>>,
    ) -> Reply<Self::DoExchangeStream> {
        let _permit = self.admit(&r)?;
        unsupported("do_exchange")
    }
}

/// Reserva a porta. Fora da própria máquina, só com certificado: a senha iria
/// aberta pela rede.
pub async fn bind(listen: SocketAddr, tls: Option<&Tls>) -> jepa_types::Result<TcpListener> {
    if !listen.ip().is_loopback() && tls.is_none() {
        return Err(Error::Invalid(format!(
            "escutar em {listen} exige certificado TLS; sem ele, só 127.0.0.1"
        )));
    }
    TcpListener::bind(listen)
        .await
        .map_err(|e| Error::io(format!("escutar em {listen}"), &e))
}

/// As conexões que chegam, sem juntar pacotes pequenos: com a junção, o fim de cada
/// resposta espera 40 ms. O `Server::tcp_nodelay` não serve, porque só vale para a
/// porta que ele mesmo abre.
fn connections(listener: TcpListener) -> TcpIncoming {
    TcpIncoming::from(listener).with_nodelay(Some(true))
}

/// Atende até `stop` terminar.
pub async fn serve(
    listener: TcpListener,
    db: Arc<Database>,
    auth: Auth,
    options: ServerOptions,
    tls: Option<Tls>,
    stop: impl Future<Output = ()>,
) -> jepa_types::Result<()> {
    let flight = JepaFlight::new(db, auth, options);
    let service = Direct {
        flight: flight.clone(),
        rest: FlightServiceServer::new(flight).max_decoding_message_size(options.max_message_bytes),
        max_ticket_bytes: options.max_message_bytes,
    };
    let bad =
        |e: tonic::transport::Error| Error::io("servidor", &std::io::Error::other(error_chain(&e)));
    let mut server = Server::builder()
        .http2_keepalive_interval(Some(Duration::from_secs(30)))
        .initial_stream_window_size(Some(8 << 20))
        .initial_connection_window_size(Some(32 << 20));
    if let Some(t) = tls {
        let identity = Identity::from_pem(t.certificate, t.key);
        server = server
            .tls_config(ServerTlsConfig::new().identity(identity))
            .map_err(bad)?;
    }
    server
        .add_service(service)
        .serve_with_incoming_shutdown(connections(listener), stop)
        .await
        .map_err(bad)
}

/// O erro do transporte esconde a causa no de dentro.
fn error_chain(e: &dyn std::error::Error) -> String {
    let mut text = e.to_string();
    let mut next = e.source();
    while let Some(e) = next {
        text += &format!(": {e}");
        next = e.source();
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Medido: 44 ms por resposta quando o TCP segura o último pacote.
    #[tokio::test]
    async fn a_resposta_nao_espera_para_sair() {
        let listener = bind("127.0.0.1:0".parse().unwrap(), None).await.unwrap();
        let to = listener.local_addr().unwrap();
        let _client = tokio::net::TcpStream::connect(to).await.unwrap();
        let accepted = connections(listener).next().await.unwrap().unwrap();
        assert!(accepted.nodelay().unwrap());
    }
}
