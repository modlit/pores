# pores

PoreSpy's image generators and some of its measurements, in Rust.

This is the engine behind [pores](https://modlit.io/pores/), which runs in the browser as WebAssembly, with nothing to install. The write-up is at [modlit.io/projects/pores](https://modlit.io/projects/pores/): *Porosity doesn't tell you whether the pores connect*.

Rebuilt from [PoreSpy](https://github.com/PMEAL/porespy).

## How it's checked

Checked against PoreSpy 3.3: identical checksums for the deterministic generators, an identical size histogram for local thickness. The scripts in `reference/` reproduce the comparison.

## Build

You need Rust (via [rustup](https://rustup.rs)) and the WebAssembly target:

```
rustup target add wasm32-unknown-unknown
cargo test --release
cargo build --release --target wasm32-unknown-unknown
```

The engine is then `target/wasm32-unknown-unknown/release/pores.wasm`, the file the page loads.

## Licence

MIT, see [LICENSE](LICENSE). Parts are ported from PoreSpy (MIT); their notices are in [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).
