fn main() {
    protobuf_codegen::Codegen::new()
        .pure()
        .cargo_out_dir("gcg_protos")
        .include("proto")
        .inputs(["proto/cmd_gcg_live.proto", "proto/cmd_gcg_pack.proto"])
        .run_from_script();
    println!("cargo::rerun-if-changed=proto/cmd_gcg_live.proto");
    println!("cargo::rerun-if-changed=proto/cmd_gcg_pack.proto");
}
