//! Como a resposta do `DoGet` chega aos bytes da rede sem copiar os tensores.
//!
//! O caminho comum copia cada lote duas vezes depois de pronto: o Arrow junta as
//! colunas em um bloco só, e o gRPC junta esse bloco com o cabeçalho. Com 67 MB por
//! lote, é metade do trabalho da entrega. Aqui as colunas grandes vão para o HTTP/2
//! como estão na memória, e só os pedaços pequenos são juntados. Quem recebe vê os
//! mesmos bytes: é o protocolo Flight de sempre.

use crate::service::JepaFlight;
use arrow_array::RecordBatch;
use arrow_buffer::Buffer;
use arrow_flight::flight_service_server::FlightServiceServer;
use arrow_flight::{FlightData, SchemaAsIpc, Ticket};
use arrow_ipc::writer::{IpcWriteOptions, StreamEncoder};
use arrow_ipc::{root_as_message, MessageHeader};
use arrow_schema::{ArrowError, Schema, SchemaRef};
use futures::stream::BoxStream;
use futures::StreamExt;
use http_body::Frame;
use http_body_util::{BodyExt, LengthLimitError, Limited, StreamBody};
use prost::encoding::{encode_key, encode_varint, WireType};
use prost::Message;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::task::{Context, Poll};
use tonic::body::Body;
use tonic::codegen::{http, BoxFuture, Bytes, Service};
use tonic::server::NamedService;
use tonic::{Code, Status};

/// Abaixo disto, copiar sai mais barato que mandar um quadro só para o pedaço.
const SMALL: usize = 16 << 10;
/// O byte da compressão e o tamanho, antes de cada mensagem gRPC.
const PREFIX: usize = 5;
/// O número do campo `data_body` no protobuf do Flight.
const DATA_BODY: u32 = 1000;
/// O que começa cada mensagem de um *stream* Arrow: a marca e o tamanho.
const IPC_PREFIX: usize = 8;

/// Uma mensagem gRPC pronta, em pedaços a mandar em seguida.
pub(crate) type Parts = Vec<Bytes>;

/// Transforma lotes em mensagens. Um por resposta.
pub(crate) struct Encoder(StreamEncoder);

impl Encoder {
    /// E a primeira mensagem, que leva o esquema.
    pub fn new(schema: &SchemaRef) -> Result<(Self, Parts), ArrowError> {
        let encoder = StreamEncoder::try_new(schema)?;
        Ok((Self(encoder), schema_message(schema)))
    }

    pub fn encode(&mut self, batch: &RecordBatch) -> Result<Vec<Parts>, ArrowError> {
        let mut input = Pieces(self.0.encode(batch)?.into());
        let mut out = Vec::new();
        while !input.0.is_empty() {
            let prefix = input.copy(IPC_PREFIX)?;
            let len = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]);
            let header = input.copy(len as usize)?;
            let m = root_as_message(&header).map_err(|e| broken(&e.to_string()))?;
            let body = usize::try_from(m.bodyLength()).map_err(|_| broken("tamanho negativo"))?;
            let is_schema = m.header_type() == MessageHeader::Schema;
            let body = input.take(body)?;
            // O esquema já foi, na primeira mensagem.
            if !is_schema {
                out.push(flight_message(header.into(), body));
            }
        }
        Ok(out)
    }
}

fn schema_message(schema: &Schema) -> Parts {
    let m = FlightData::from(SchemaAsIpc::new(schema, &IpcWriteOptions::default()));
    flight_message(m.data_header, Vec::new())
}

fn broken(why: &str) -> ArrowError {
    ArrowError::IpcError(format!("mensagem do próprio servidor: {why}"))
}

/// O `FlightData` com esse cabeçalho e esse corpo, e o prefixo do gRPC.
fn flight_message(data_header: Bytes, body: Vec<Buffer>) -> Parts {
    let body_len: usize = body.iter().map(Buffer::len).sum();
    let head = FlightData {
        data_header,
        ..FlightData::default()
    };
    let mut small = vec![0u8; PREFIX];
    head.encode(&mut small).expect("um Vec cresce");
    if body_len > 0 {
        encode_key(DATA_BODY, WireType::LengthDelimited, &mut small);
        encode_varint(body_len as u64, &mut small);
    }
    let len = (small.len() - PREFIX + body_len) as u32;
    small[1..PREFIX].copy_from_slice(&len.to_be_bytes());

    let mut out = Vec::new();
    for b in body {
        if b.len() < SMALL {
            small.extend_from_slice(&b);
        } else {
            if !small.is_empty() {
                out.push(std::mem::take(&mut small).into());
            }
            out.push(Bytes::from_owner(Owned(b)));
        }
    }
    if !small.is_empty() {
        out.push(small.into());
    }
    out
}

/// Um pedaço de coluna, vivo até a rede terminar com ele.
struct Owned(Buffer);

impl AsRef<[u8]> for Owned {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

/// Os pedaços que o Arrow deu, na ordem.
struct Pieces(VecDeque<Buffer>);

impl Pieces {
    /// Os próximos `n` bytes, nos pedaços em que estiverem.
    fn take(&mut self, mut n: usize) -> Result<Vec<Buffer>, ArrowError> {
        let mut out = Vec::new();
        while n > 0 {
            let first = self.0.pop_front().ok_or_else(|| broken("cortada"))?;
            if first.len() > n {
                self.0.push_front(first.slice(n));
                out.push(first.slice_with_length(0, n));
                break;
            }
            n -= first.len();
            out.push(first);
        }
        // Pedaço vazio no fim não pode parecer outra mensagem.
        while self.0.front().is_some_and(Buffer::is_empty) {
            self.0.pop_front();
        }
        Ok(out)
    }

    fn copy(&mut self, n: usize) -> Result<Vec<u8>, ArrowError> {
        Ok(self.take(n)?.iter().flat_map(|b| b.to_vec()).collect())
    }
}

/// O serviço Flight, com o `DoGet` atendido aqui e o resto pelo caminho comum.
#[derive(Debug, Clone)]
pub(crate) struct Direct {
    pub flight: JepaFlight,
    pub rest: FlightServiceServer<JepaFlight>,
    pub max_ticket_bytes: usize,
}

impl NamedService for Direct {
    const NAME: &'static str = FlightServiceServer::<JepaFlight>::NAME;
}

impl Service<http::Request<Body>> for Direct {
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Infallible>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, r: http::Request<Body>) -> Self::Future {
        if r.uri().path() != "/arrow.flight.protocol.FlightService/DoGet" {
            return self.rest.call(r);
        }
        let (flight, limit) = (self.flight.clone(), self.max_ticket_bytes);
        Box::pin(async move {
            Ok(match get(flight, r, limit).await {
                Ok(messages) => respond(messages),
                Err(e) => e.into_http(),
            })
        })
    }
}

async fn get(
    flight: JepaFlight,
    r: http::Request<Body>,
    limit: usize,
) -> Result<BoxStream<'static, Result<Parts, Status>>, Status> {
    let (head, body) = r.into_parts();
    let bytes = Limited::new(body, limit + PREFIX).collect().await;
    let bytes = bytes.map_err(|e| match e.downcast::<Status>() {
        Ok(s) => *s,
        Err(e) if e.is::<LengthLimitError>() => Status::out_of_range(format!(
            "JEPA_E_TOO_LARGE: o pedido passa do teto de {limit} bytes"
        )),
        Err(e) => Status::new(Code::Unknown, e.to_string()),
    })?;
    let ticket = ticket(bytes.to_bytes())?;
    let request = http::Request::from_parts(head, ticket);
    flight.get(tonic::Request::from_http(request)).await
}

/// A única mensagem do pedido.
fn ticket(b: Bytes) -> Result<Ticket, Status> {
    let bad = |why: &str| Status::invalid_argument(format!("JEPA_E_INVALID: pedido gRPC {why}"));
    let Some((prefix, rest)) = b.split_at_checked(PREFIX) else {
        return Err(bad("sem mensagem"));
    };
    if prefix[0] != 0 {
        return Err(Status::unimplemented(
            "JEPA_E_UNSUPPORTED: pedido comprimido",
        ));
    }
    let len = u32::from_be_bytes([prefix[1], prefix[2], prefix[3], prefix[4]]);
    if rest.len() != len as usize {
        return Err(bad("com tamanho errado"));
    }
    Ticket::decode(rest).map_err(|e| bad(&e.to_string()))
}

/// As mensagens, e no fim, como manda o gRPC, a situação.
fn respond(messages: BoxStream<'static, Result<Parts, Status>>) -> http::Response<Body> {
    let frames = futures::stream::unfold(Some(messages), |from| async move {
        let mut from = from?;
        let (end, pieces) = match from.next().await {
            Some(Ok(pieces)) => (None, pieces),
            Some(Err(e)) => (Some(e), Vec::new()),
            None => (Some(Status::ok("")), Vec::new()),
        };
        let Some(end) = end else {
            let data = pieces.into_iter().map(|b| Ok(Frame::data(b)));
            return Some((data.collect::<Vec<_>>(), Some(from)));
        };
        let mut trailers = http::HeaderMap::new();
        let frame = end
            .add_header(&mut trailers)
            .map(|()| Frame::trailers(trailers));
        Some((vec![frame], None))
    });
    let body = StreamBody::new(frames.flat_map(futures::stream::iter));
    let mut r = http::Response::new(Body::new(body));
    r.headers_mut().insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/grpc"),
    );
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{ArrayRef, Int64Array, StringArray, UInt16Array};
    use arrow_flight::decode::FlightRecordBatchStream;
    use futures::TryStreamExt;
    use std::sync::Arc;

    /// O que um cliente gRPC vê: junta os pedaços, e confere cada prefixo.
    fn received(parts: &[Parts]) -> Vec<FlightData> {
        parts
            .iter()
            .map(|p| {
                let all: Vec<u8> = p.iter().flat_map(|b| b.to_vec()).collect();
                let len = u32::from_be_bytes(all[1..PREFIX].try_into().unwrap());
                assert_eq!((all[0], len as usize), (0, all.len() - PREFIX));
                FlightData::decode(&all[PREFIX..]).unwrap()
            })
            .collect()
    }

    fn batch(n: usize) -> RecordBatch {
        let big = UInt16Array::from_iter_values((0..n * 1000).map(|i| i as u16));
        let big = crate::arrow::fixed(
            Arc::new(arrow_schema::Field::new(
                "item",
                arrow_schema::DataType::UInt16,
                false,
            )),
            1000,
            Arc::new(big),
            (0..n).map(|i| i % 5 != 2).collect(),
        );
        let text = StringArray::from_iter((0..n).map(|i| (i % 3 != 0).then(|| "x".repeat(i))));
        let small = Int64Array::from_iter_values(0..n as i64);
        RecordBatch::try_from_iter_with_nullable([
            ("big", big.unwrap() as ArrayRef, true),
            ("text", Arc::new(text) as ArrayRef, true),
            ("small", Arc::new(small) as ArrayRef, false),
        ])
        .unwrap()
    }

    #[tokio::test]
    async fn jepa_0009_r11_as_mensagens_sao_flight_comum() {
        // De nada a megabytes: só pedaço pequeno, só grande, e os dois.
        let all: Vec<_> = [7, 0, 1, 40, 900, 33].map(batch).into();
        let (mut e, first) = Encoder::new(&all[0].schema()).unwrap();
        let mut parts = vec![first];
        for b in &all {
            parts.extend(e.encode(b).unwrap());
        }
        assert_eq!(parts.len(), 1 + all.len());
        let data = received(&parts);
        let got: Vec<_> =
            FlightRecordBatchStream::new_from_flight_data(futures::stream::iter(data).map(Ok))
                .try_collect()
                .await
                .unwrap();
        assert_eq!(got, all);
    }

    #[test]
    fn a_coluna_grande_nao_e_copiada() {
        let b = batch(900);
        let (mut e, _) = Encoder::new(&b.schema()).unwrap();
        let parts = e.encode(&b).unwrap();
        let at = b.column(0).to_data().child_data()[0].buffers()[0].as_ptr();
        assert!(parts[0].iter().any(|p| p.as_ptr() == at));
    }

    #[test]
    fn pedido_malformado_e_recusado() {
        let t = Ticket::new("oi");
        let mut good = vec![0, 0, 0, 0, t.encoded_len() as u8];
        t.encode(&mut good).unwrap();
        assert_eq!(ticket(good.clone().into()).unwrap(), t);
        let changed = |at: usize, to: u8| {
            let mut b = good.clone();
            b[at] = to;
            ticket(b.into()).unwrap_err().code()
        };
        assert_eq!(changed(0, 1), Code::Unimplemented);
        assert_eq!(changed(4, 9), Code::InvalidArgument);
        assert_eq!(changed(1, 255), Code::InvalidArgument);
        assert_eq!(changed(PREFIX, 0xff), Code::InvalidArgument);
        for n in 0..good.len() {
            assert!(ticket(good[..n].to_vec().into()).is_err(), "{n}");
        }
    }
}
