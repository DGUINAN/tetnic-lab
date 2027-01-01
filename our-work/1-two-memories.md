# 1. Each half of the processor reads its own memory

**In one sentence:** on computers whose processor cores belong to two memory areas, every core now works on the part of the model that lies next to it.

## What it is

Writing a word means reading a large part of the model from memory. Big Xeons often have two memory areas. A core reads its own area quickly and the other one more slowly. Normally nobody pays attention to which core reads what, and a good part of the speed is lost.

## Our approach

- While loading, each weight table is cut in two. The first half goes to area A, the second to area B.
- The cores of area A take their work from the front of the list, those of area B from the back. So nearly everybody reads from nearby.
- Near the end they help each other, so nobody stands idle.
- The sums themselves aren't touched. That's why the text stays the same.

## What we measured

Qwen4-35B-A3B in 4 bit, one Xeon E5-2696 v3 from 2014 with two memory areas, 16 threads, six questions at temperature 0, all experts in use:

| | Before | After |
|---|---|---|
| Writing | 12.0 tokens/s | **17.3 tokens/s (+44 %)** |
| Reading a text of 7,900 tokens | 66 tokens/s | 76 tokens/s |
| Text of the answers | | the same, character by character |

Fixing the threads to cores alone brought nothing. It's the placement that does it.

## How to run it

See which cores belong to which memory area:

```bash
lscpu | grep NUMA
```

`start/veltra.sh` does this by itself when it finds two areas and enough memory. By hand, name cores from **both** areas. In this example area 0 has the cores 0 to 8 and area 1 the cores 9 to 17, and we leave one core of each free for the system:

```bash
VELTRA_NUMA_SPLIT=1 \
VELTRA_PIN=0,1,2,3,4,5,6,7,9,10,11,12,13,14,15,16 \
VELTRA_PREFILL_THREADS=16 \
build/veltra-server --model models/qwen4-35b-a3b.vlt --host 127.0.0.1 --port 8131 --threads 16 --ctx 32768
```

- It needs about **21 GB more memory**, because the weights are copied into place.
- Keep other heavy work away from these cores.
- **Away with it:** leave out `VELTRA_NUMA_SPLIT`. Without it nothing changes.
- It helps only where the cores you name lie in two areas. Measure before and after on your own machine.

We tested two areas of one processor. Two whole processors with one model across both: not tested with this split.

## On the way to a first-class endpoint

Placing weights becomes a job of the expert store in our core. Each memory area keeps whole experts, and its own cores compute them. Then it also works across two processors, and for several people at once. The test stays the same: not one character may change.
