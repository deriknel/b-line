# qwen38: Qwen3.8 Flash-Next (MoE + Gated DeltaNet + QSA + PLE + HC; TP2 + EP2).
# Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
xenithium_arch_sources(
  HOST   arch.cpp experts.cpp ple_table.cpp mtp.cpp
  DEVICE expert_store.cpp head.cpp hc.cpp moe.cpp gdn.cpp qsa.cpp ple.cpp model.cpp drafter.cpp dspine2.cpp prefill.cpp prefix.cpp kv_spill.cpp
  SERVE  step_model.cpp serve.cpp)
