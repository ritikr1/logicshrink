"""logicshrink: train LLM weights to synthesize into fewer logic gates."""
from .csd import csd_digits, csd_nonzeros, csd_cost, csd_round
from .tile import TileIR, build_ir, emit_verilog, acc_bits, eval_verilog
