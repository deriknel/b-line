// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/arch/hy41/hy41_iq_loader.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace xenithium::arch::hy41 {
namespace {

void pread_exact(int fd, void *dst, size_t nbytes, uint64_t offset, const std::string &ctx) {
  uint8_t *p = reinterpret_cast<uint8_t *>(dst);
  size_t done = 0;
  while (done < nbytes) {
    const ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("hy41_iq_loader: pread failed on " + ctx + ": " + std::strerror(errno));
    }
    if (r == 0) {
      throw std::runtime_error("hy41_iq_loader: unexpected EOF on " + ctx);
    }
    done += static_cast<size_t>(r);
  }
}

struct ScopedFd {
  int fd = -1;
  explicit ScopedFd(const std::string &path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("hy41_iq_loader: open failed: " + path + ": " + std::strerror(errno));
  }
  ~ScopedFd() {
    if (fd >= 0) ::close(fd);
  }
  ScopedFd(const ScopedFd &) = delete;
  ScopedFd &operator=(const ScopedFd &) = delete;
};

Hy41MatrixFmt detect_one_matrix(const model::Checkpoint &ck, const std::string &base_name) {
  if (ck.find(base_name + "_iq3_s")) return Hy41MatrixFmt::iq3s;
  if (ck.find(base_name + "_iq2_s")) return Hy41MatrixFmt::iq2s;
  if (ck.find(base_name + "_iq2_xxs")) return Hy41MatrixFmt::iq2xxs;
  if (ck.find(base_name + "_iq1_m")) return Hy41MatrixFmt::iq1m;
  if (ck.find(base_name + "_iq1_s")) return Hy41MatrixFmt::iq1s;
  if (ck.find(base_name + "_packed") && ck.find(base_name + "_scale")) return Hy41MatrixFmt::int4;
  throw std::runtime_error("hy41_iq_loader: missing expert tensor for " + base_name +
                           " (expected _packed+_scale or _iq3_s/_iq2_s/_iq2_xxs/_iq1_m/_iq1_s)");
}

std::string iq_tensor_name(const std::string &base_name, Hy41MatrixFmt fmt) {
  return base_name + "_" + hy41_matrix_fmt_name(fmt);
}

void read_expert_slices(const model::Checkpoint &ck, const std::string &tensor_name,
                        const std::vector<int32_t> &slot_to_global, size_t bytes_per_expert,
                        uint8_t *dst_buf) {
  const model::TensorInfo &ti = ck.at(tensor_name);
  if (ti.shape.empty()) {
    throw std::runtime_error("hy41_iq_loader: scalar tensor unexpected for " + tensor_name);
  }
  const int64_t n_exp_total = ti.shape[0];
  if (static_cast<uint64_t>(n_exp_total) * bytes_per_expert != ti.bytes) {
    throw std::runtime_error("hy41_iq_loader: byte size mismatch for " + tensor_name);
  }
  const std::string &shard_path = ck.shards().at(ti.shard).path;
  ScopedFd sfd(shard_path);
  for (size_t slot = 0; slot < slot_to_global.size(); ++slot) {
    const int32_t ge = slot_to_global[slot];
    if (ge < 0 || ge >= n_exp_total) {
      throw std::out_of_range("hy41_iq_loader: expert index out of range for " + tensor_name);
    }
    const uint64_t off = ti.offset + static_cast<uint64_t>(ge) * bytes_per_expert;
    pread_exact(sfd.fd, dst_buf + slot * bytes_per_expert, bytes_per_expert, off, tensor_name);
  }
}

}  // namespace

size_t hy41_matrix_expert_bytes(int out_dim, int cols, Hy41MatrixFmt fmt) {
  if (out_dim <= 0 || cols <= 0) return 0;
  if (fmt == Hy41MatrixFmt::int4) {
    return static_cast<size_t>(out_dim) *
           (static_cast<size_t>(cols / 8) * 4u + static_cast<size_t>(cols / 128) * 2u);
  }
  return static_cast<size_t>(out_dim) * static_cast<size_t>(cols / 256) * hy41_iq_block_bytes(hy41_to_iq_fmt(fmt));
}

Hy41LayerFormat detect_hy41_layer_formats(const model::Checkpoint &ck, int lid) {
  const std::string pfx = "model.layers." + std::to_string(lid) + ".mlp.experts.";
  Hy41LayerFormat lf;
  lf.layer_id = lid;
  lf.gu_fmt = detect_one_matrix(ck, pfx + "gate_up_proj");
  lf.dn_fmt = detect_one_matrix(ck, pfx + "down_proj");
  return lf;
}

Hy41PackSummary detect_hy41_pack_summary(const model::Checkpoint &ck, int n_layers, int first_k_dense,
                                         int n_experts, int moe_hidden, int moe_inter) {
  Hy41PackSummary sum;
  sum.n_moe_layers = std::max(0, n_layers - first_k_dense);
  sum.layers.reserve(static_cast<size_t>(sum.n_moe_layers));
  for (int lid = first_k_dense; lid < n_layers; ++lid) {
    const Hy41LayerFormat lf = detect_hy41_layer_formats(ck, lid);
    sum.layers.push_back(lf);
    if (lf.has_iq()) sum.has_any_iq = true;
    sum.gu_counts[static_cast<size_t>(lf.gu_fmt)] += 1;
    sum.dn_counts[static_cast<size_t>(lf.dn_fmt)] += 1;
    sum.routed_bytes_all_experts +=
        static_cast<size_t>(n_experts) *
        (hy41_matrix_expert_bytes(2 * moe_inter, moe_hidden, lf.gu_fmt) +
         hy41_matrix_expert_bytes(moe_hidden, moe_inter, lf.dn_fmt));
  }
  return sum;
}

Hy41LayerExpertsHost load_hy41_layer_experts_host(const model::Checkpoint &ck, int lid,
                                                  const std::vector<int32_t> &slot_to_global,
                                                  int moe_hidden, int moe_inter, bool keep_raw_iq) {
  if (slot_to_global.empty()) throw std::invalid_argument("load_hy41_layer_experts_host: empty slot_to_global");
  if ((moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("load_hy41_layer_experts_host: dims must be multiples of 256");
  }
  Hy41LayerExpertsHost out;
  out.fmt = detect_hy41_layer_formats(ck, lid);
  out.moe_hidden = moe_hidden;
  out.moe_inter = moe_inter;
  out.e_local = static_cast<int>(slot_to_global.size());
  out.slot_to_global = slot_to_global;

  const std::string pfx = "model.layers." + std::to_string(lid) + ".mlp.experts.";

  // 1. gate_up_proj [2 * moe_inter, moe_hidden]
  if (out.fmt.gu_fmt == Hy41MatrixFmt::int4) {
    const size_t pk_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 8);
    const size_t sc_e = static_cast<size_t>(2 * moe_inter) * static_cast<size_t>(moe_hidden / 128);
    out.gu_int4_packed.resize(static_cast<size_t>(out.e_local) * pk_e);
    out.gu_int4_scale.resize(static_cast<size_t>(out.e_local) * sc_e);
    read_expert_slices(ck, pfx + "gate_up_proj_packed", slot_to_global, pk_e * 4u,
                       reinterpret_cast<uint8_t *>(out.gu_int4_packed.data()));
    read_expert_slices(ck, pfx + "gate_up_proj_scale", slot_to_global, sc_e * 2u,
                       reinterpret_cast<uint8_t *>(out.gu_int4_scale.data()));
  } else {
    const Hy41IqFmt iq = hy41_to_iq_fmt(out.fmt.gu_fmt);
    const size_t exp_b = hy41_matrix_expert_bytes(2 * moe_inter, moe_hidden, out.fmt.gu_fmt);
    std::vector<uint8_t> raw(static_cast<size_t>(out.e_local) * exp_b);
    read_expert_slices(ck, iq_tensor_name(pfx + "gate_up_proj", out.fmt.gu_fmt), slot_to_global, exp_b, raw.data());
    if (keep_raw_iq) {
      out.gu_iq_raw = std::move(raw);
    } else {
      out.gu_iq_soa16.resize(raw.size() / 2u);
      repack_hy41_iq_soa16(raw.data(), reinterpret_cast<uint8_t *>(out.gu_iq_soa16.data()),
                           out.e_local, 2 * moe_inter, moe_hidden, iq);
    }
  }

  // 2. down_proj [moe_hidden, moe_inter]
  if (out.fmt.dn_fmt == Hy41MatrixFmt::int4) {
    const size_t pk_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 8);
    const size_t sc_e = static_cast<size_t>(moe_hidden) * static_cast<size_t>(moe_inter / 128);
    out.dn_int4_packed.resize(static_cast<size_t>(out.e_local) * pk_e);
    out.dn_int4_scale.resize(static_cast<size_t>(out.e_local) * sc_e);
    read_expert_slices(ck, pfx + "down_proj_packed", slot_to_global, pk_e * 4u,
                       reinterpret_cast<uint8_t *>(out.dn_int4_packed.data()));
    read_expert_slices(ck, pfx + "down_proj_scale", slot_to_global, sc_e * 2u,
                       reinterpret_cast<uint8_t *>(out.dn_int4_scale.data()));
  } else {
    const Hy41IqFmt iq = hy41_to_iq_fmt(out.fmt.dn_fmt);
    const size_t exp_b = hy41_matrix_expert_bytes(moe_hidden, moe_inter, out.fmt.dn_fmt);
    std::vector<uint8_t> raw(static_cast<size_t>(out.e_local) * exp_b);
    read_expert_slices(ck, iq_tensor_name(pfx + "down_proj", out.fmt.dn_fmt), slot_to_global, exp_b, raw.data());
    if (keep_raw_iq) {
      out.dn_iq_raw = std::move(raw);
    } else {
      out.dn_iq_soa16.resize(raw.size() / 2u);
      repack_hy41_iq_soa16(raw.data(), reinterpret_cast<uint8_t *>(out.dn_iq_soa16.data()),
                           out.e_local, moe_hidden, moe_inter, iq);
    }
  }

  return out;
}

Hy41LayerExpertsDev upload_hy41_layer_experts(sycl::queue &q, const Hy41LayerExpertsHost &host, int hot_experts) {
  Hy41LayerExpertsDev dev;
  dev.fmt = host.fmt;
  dev.e_local = host.e_local;
  dev.hot_experts = std::clamp(hot_experts, 0, host.e_local);
  dev.moe_hidden = host.moe_hidden;
  dev.moe_inter = host.moe_inter;
  const int cold = dev.e_local - dev.hot_experts;

  auto copy_int4 = [&](const std::vector<uint32_t> &pk, const std::vector<uint16_t> &sc,
                       size_t pk_e, size_t sc_e,
                       uint32_t *&pk_d, bf16 *&sc_d, uint32_t *&pk_h, uint16_t *&sc_h) {
    if (dev.hot_experts > 0) {
      const size_t n_pk = static_cast<size_t>(dev.hot_experts) * pk_e;
      const size_t n_sc = static_cast<size_t>(dev.hot_experts) * sc_e;
      pk_d = sycl::malloc_device<uint32_t>(n_pk, q);
      sc_d = sycl::malloc_device<bf16>(n_sc, q);
      q.memcpy(pk_d, pk.data(), n_pk * sizeof(uint32_t));
      q.memcpy(sc_d, sc.data(), n_sc * sizeof(uint16_t));
    }
    if (cold > 0) {
      const size_t n_pk = static_cast<size_t>(cold) * pk_e;
      const size_t n_sc = static_cast<size_t>(cold) * sc_e;
      pk_h = sycl::malloc_host<uint32_t>(n_pk, q);
      sc_h = sycl::malloc_host<uint16_t>(n_sc, q);
      std::memcpy(pk_h, pk.data() + static_cast<size_t>(dev.hot_experts) * pk_e, n_pk * sizeof(uint32_t));
      std::memcpy(sc_h, sc.data() + static_cast<size_t>(dev.hot_experts) * sc_e, n_sc * sizeof(uint16_t));
    }
  };

  auto copy_iq = [&](const std::vector<uint16_t> &soa, size_t u16_e, uint16_t *&d_ptr, uint16_t *&h_ptr) {
    if (dev.hot_experts > 0) {
      const size_t n_u16 = static_cast<size_t>(dev.hot_experts) * u16_e;
      d_ptr = sycl::malloc_device<uint16_t>(n_u16, q);
      q.memcpy(d_ptr, soa.data(), n_u16 * sizeof(uint16_t));
    }
    if (cold > 0) {
      const size_t n_u16 = static_cast<size_t>(cold) * u16_e;
      h_ptr = sycl::malloc_host<uint16_t>(n_u16, q);
      std::memcpy(h_ptr, soa.data() + static_cast<size_t>(dev.hot_experts) * u16_e, n_u16 * sizeof(uint16_t));
    }
  };

  try {
    if (host.fmt.gu_fmt == Hy41MatrixFmt::int4) {
      copy_int4(host.gu_int4_packed, host.gu_int4_scale,
                static_cast<size_t>(2 * host.moe_inter) * static_cast<size_t>(host.moe_hidden / 8),
                static_cast<size_t>(2 * host.moe_inter) * static_cast<size_t>(host.moe_hidden / 128),
                dev.gu_int4_packed_dev, dev.gu_int4_scale_dev, dev.gu_int4_packed_host, dev.gu_int4_scale_host);
    } else {
      const size_t u16_e = hy41_matrix_expert_bytes(2 * host.moe_inter, host.moe_hidden, host.fmt.gu_fmt) / 2u;
      copy_iq(host.gu_iq_soa16, u16_e, dev.gu_iq_soa16_dev, dev.gu_iq_soa16_host);
    }
    if (host.fmt.dn_fmt == Hy41MatrixFmt::int4) {
      copy_int4(host.dn_int4_packed, host.dn_int4_scale,
                static_cast<size_t>(host.moe_hidden) * static_cast<size_t>(host.moe_inter / 8),
                static_cast<size_t>(host.moe_hidden) * static_cast<size_t>(host.moe_inter / 128),
                dev.dn_int4_packed_dev, dev.dn_int4_scale_dev, dev.dn_int4_packed_host, dev.dn_int4_scale_host);
    } else {
      const size_t u16_e = hy41_matrix_expert_bytes(host.moe_hidden, host.moe_inter, host.fmt.dn_fmt) / 2u;
      copy_iq(host.dn_iq_soa16, u16_e, dev.dn_iq_soa16_dev, dev.dn_iq_soa16_host);
    }
    q.wait();
  } catch (...) {
    free_hy41_layer_experts(q, dev);
    throw;
  }
  return dev;
}

void free_hy41_layer_experts(sycl::queue &q, Hy41LayerExpertsDev &d) {
  if (d.gu_int4_packed_dev) sycl::free(d.gu_int4_packed_dev, q);
  if (d.gu_int4_scale_dev) sycl::free(d.gu_int4_scale_dev, q);
  if (d.gu_iq_soa16_dev) sycl::free(d.gu_iq_soa16_dev, q);
  if (d.dn_int4_packed_dev) sycl::free(d.dn_int4_packed_dev, q);
  if (d.dn_int4_scale_dev) sycl::free(d.dn_int4_scale_dev, q);
  if (d.dn_iq_soa16_dev) sycl::free(d.dn_iq_soa16_dev, q);
  if (d.gu_int4_packed_host) sycl::free(d.gu_int4_packed_host, q);
  if (d.gu_int4_scale_host) sycl::free(d.gu_int4_scale_host, q);
  if (d.gu_iq_soa16_host) sycl::free(d.gu_iq_soa16_host, q);
  if (d.dn_int4_packed_host) sycl::free(d.dn_int4_packed_host, q);
  if (d.dn_int4_scale_host) sycl::free(d.dn_int4_scale_host, q);
  if (d.dn_iq_soa16_host) sycl::free(d.dn_iq_soa16_host, q);
  d = {};
}

}  // namespace xenithium::arch::hy41
