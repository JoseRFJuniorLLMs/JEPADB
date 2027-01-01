//! O comando `jepadb`.

fn main() {
    let args = std::env::args().skip(1);
    let code = jepa_server::cli::run(&jepa_types::Env::os(), args, &mut std::io::stdout());
    std::process::exit(code);
}
