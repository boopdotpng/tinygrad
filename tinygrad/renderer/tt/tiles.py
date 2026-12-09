"""Blackhole face instruction selection."""
from tinygrad.dtype import dtypes
from tinygrad.renderer.tt.dst import config
from tinygrad.renderer.tt.isa import ins
from tinygrad.runtime.autogen.tt import cfg, tensix

FMT: dict = {dtypes.float32: cfg.DataFormat.FLOAT32, dtypes.float16: cfg.DataFormat.FLOAT16,
                                    dtypes.bfloat16: cfg.DataFormat.FLOAT16_B, dtypes.int32: cfg.DataFormat.INT32,
                                    dtypes.uint32: cfg.DataFormat.INT32, dtypes.int16: cfg.DataFormat.UINT16,
                                    dtypes.uint16: cfg.DataFormat.UINT16, **{dt:cfg.DataFormat.INT8 for dt in (dtypes.bool,dtypes.int8,dtypes.uint8)}}

def _unpack_sets(n:int, i:int, dt, row:int) -> list[cfg.Set]:
  up, sz = cfg.UNPACK[0], dt.itemsize
  fmt = FMT[dt]
  out = fmt if dt.itemsize < 4 else cfg.DataFormat.FLOAT32
  return [up.in_fmt(fmt), up.out_fmt(out), up.y_dim(1), up.z_dim(1), up.x_dim(n), up.transpose(0), up.lf8_e4m3(0),
          up.override_fmt(1), up.row_stride(16*sz), up.face_stride(n*sz), up.add_dst_addr_cntr(1),
          up.disable_zero_compress[i](1), up.context_in_fmt[i](fmt), up.context_out_fmt[i](out), up.unpack_to_dst[i](1),
          up.tile_x_dim[i](n), up.dst_addr[i](64 + row*16), cfg.MATH.srca_unsigned(int(sz == 1))]

def _pack_config(dt, reg_dt=dtypes.float):
  pk, pc, m = cfg.PACK, cfg.PACK.ctx[0], cfg.PACK_ADDR_MOD
  row = 4 if reg_dt.itemsize == 4 else 2  # bytes of a Dst datum: narrow integers sit in 16-bit rows
  # Bytes leave Dst as pairs in the 16-bit datums of even columns (see sfpu.dst_store): pack those as UINT16, the rest dropped.
  pairs = dt.itemsize == 1
  assert not pairs or reg_dt == dtypes.uint16, f"TT packs {dt} only from byte pairs, not {reg_dt}"
  return [config(pc.disable_zero_compress(1),pc.in_fmt(FMT[reg_dt] if row==2 else cfg.DataFormat.FLOAT32),
                 pc.out_fmt(cfg.DataFormat.UINT16 if pairs else FMT[dt]),pc.downsample_mask(0x5555 if pairs else 0xffff),
                 pk.lf8_e4m3(0),pk.read_unsigned(0),pk.read_int8(0),
                 pc.exp_section_size(0),pc.l1_acc(0),pc.disable_pack_zero_flags(0),pk.read_32b(int(row==4)),
                 pk.y_stride(16*row),pk.z_stride(256*row),
                 pk.w_stride(1024*row),pc.pack_per_xy_plane(0),pc.pack_reads_per_xy_plane(16),pk.edge_mask[0](0xffff),pk.edge_mode(0),
                 pk.row_set_select(0),pk.row_set_mapping[0](0),pre_stall=(tensix.Stall.CFG,tensix.Wait.PACK0)),
          config(m[0].ysrc_incr(4),m[0].ydst_incr(4),m[1].ysrc_clear(1),m[1].ydst_clear(1),m[1].zsrc_clear(1))]

