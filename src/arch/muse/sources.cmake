# muse: Muse-Glimmer-1.5-30B (text-only): dense causal transformer, gated GQA attention, [Local, Local, Local,
# Global] x 13, RoPE on the local layers only.
# HOST: config, INT4/BF16 checkpoint reader (the CPU preview), host forward, the engine Arch (arch.cpp).
# DEVICE: the B70 runtime of the engine path (engine_model.cpp: W4 ct_zp g32 XMX GEMMs through the DenseStore, the
#   Muse attention/norm kernels in engine_kernels.cpp).
# SERVE: the serving backend (serve.cpp).
# Changed in 2026 by nxtlvltech: new arch module (not upstream; see NOTICE, CHANGES.md).
xenithium_arch_sources(
  HOST config.cpp weights.cpp model.cpp arch.cpp
  DEVICE engine_model.cpp engine_kernels.cpp vision.cpp
  SERVE serve.cpp)
