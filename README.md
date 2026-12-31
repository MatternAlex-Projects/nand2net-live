# Nand2Net (live demo)

A whole computer built from a single kind of part, the NAND gate, with an AI inside that is also nothing but NAND gates.

**Open it in the browser:** https://matternalex-projects.github.io/nand2net-live/

<img src="docs/chip-live.jpg" alt="Chip live: the whole computer simulated gate by gate in the browser, the AI part has just recognised the digit 9">

## What it is

- **Own processor:** a 16-bit CPU with its own instruction set, an assembler and a small language with a compiler.
- **AI as a circuit:** a network of logic gates trained like a neural network, then translated into 13,641 NAND gates. It recognises 92.5 % of handwritten digits (MNIST test set).
- **One chip:** CPU, registers, 64-word RAM, multiplier and the AI as one netlist of 23,060 NAND gates and 1,468 flip-flops.

The start page runs that exact netlist in your browser: every gate is evaluated once per clock tick.

## Pages

| Page | What you see |
|---|---|
| `index.html` | Chip live: the whole computer, gate by gate, pick a program and a digit |
| `trainieren.html` | Train your own AI chip: draw your own symbols, train in seconds, get a NAND circuit, share it by link or export Verilog |
| `logik.html` | Truth table or formula to the smallest NAND circuit, step by step, every row checked, Verilog export |
| `labor.html` | The lab: gates, adder, ALU, flip-flop, CPU stepper, draw a digit |
| `einfach.html` | The gate network explained in five steps |
| `roentgen.html` | Every NAND gate of the AI on one screen |
| `training.html` | Replay of the training |
| `detektiv.html` | Which pixels carry an answer, and how few flips fool it |
| `kosmos.html` | All gates and wires in 3D |
| `soc.html`, `rechner.html`, `werkstatt.html` | The CPU asking the AI, a handwriting calculator, the circuit workshop |
| `chip.html` | The chip rendered in Blender |

## The AI code

`gatenet/` is the Python code of the AI (numpy, scipy, Pillow). The core model and training loop are `model.py` and `train.py`
(about 210 lines); the rest translates the trained network into NAND gates (`netlist.py`, `build.py`, `synth.py`), writes Verilog
(`verilog.py`) and tests robustness. `trained.npz` is the shipped model. The scripts expect the full project layout
(`data/` for the datasets), so this folder is for reading, not a ready-to-run package.

## Honest limits

- One flipped pixel changes the answer for about 18 % of digits.
- A normal neural network reaches over 99 % on the same digits.
- The design has not run on a real FPGA yet.

## Rights

© 2026 Alex Mattern. All rights reserved. You may view the code here; no licence to reuse it is granted.
