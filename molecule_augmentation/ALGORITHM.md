# Chemical-space repair algorithm

Chemical-space repair selects valid molecular edits that are expected to improve
training coverage. It is applied within an outer training split. Each input
SMILES is canonicalized and validated before candidate generation.

```mermaid
flowchart TD
    T[Outer training split] --> E[Mask neighborhoods, property bands, or scaffolds]
    E --> V[Visible molecules]
    E --> H[Hidden molecules for reward evaluation]
    V --> S[GIN context encoder, calibrated teacher, and prediction probe]
    S --> B[One-step and two-step edit batches]
    S --> C[Matched control training]
    B --> U[Probe update with a candidate batch]
    C --> R[Hidden-region loss improvement]
    U --> R
    H --> R
    R --> P[ExtraTrees batch-gain model]
    T --> F[Refit the state on the full training split]
    F --> A[Select regions, edit families, lengths, and supervision modes]
    P --> A
    A --> O[Generated structures and target metadata]
    O --> N[Update probe and structure coverage]
    N --> A
```

## Masking episodes and reward

By default, the policy learns from eight episodes with up to eight batch trials per episode. After canonical deduplication, each episode masks one neighborhood, contiguous
property band, or scaffold group. Regression duplicates are averaged. Conflicting
binary labels for the same canonical identity raise an error. If a scaffold group
is unavailable, the implementation falls back to a neighborhood mask. A
classification property-band episode uses a stratified split.

Only visible molecules fit the encoder, teacher, and probe. Hidden molecules are
used to build the episode and compute its reward. For candidate batch `B` and
supervision mode `m`, the reward is

$$
r(B,m) = L_H(f_{V,\mathrm{control}}) - L_H(f_{V+B,m}).
$$

For regression, `L` is the mean absolute error after standardizing the visible
training target. For classification, `L` is binary cross-entropy. The control and
augmented probes start from the same parameters and use the same original
minibatches and optimizer settings. Both positive and negative gains are retained
when fitting the ExtraTrees gain model.

The batch features include local out-of-fold error, graph-embedding distance,
teacher uncertainty, structural novelty, edit length, descriptor changes, local
property response, probe-teacher disagreement, and newly covered structures. Batch
statistics include means, standard deviations, supervision mode, and batch size.

## Teachers and pseudo-labels

The regression teacher uses three-fold out-of-fold residual calibration. The
classification teacher uses nested stratified out-of-fold sigmoid calibration.
Teacher risk and similarity to training structures gate pseudo-labels. Accepted
pseudo-label weights are capped at 0.5. A rejected target is stored as missing
with zero target weight. Classification pseudo-labels are soft probabilities and
use binary cross-entropy.

## Candidate generation and selection

The chemistry module supports seven edit families.

- Append a carbon atom
- Append a polar atom
- Append a halogen
- Replace a terminal atom
- Replace an aromatic carbon or nitrogen
- Remove a terminal atom
- Append a small fragment

Some proposals contain two sequential edits. Each path stores the source
canonical SMILES, the operation at every step, and the atom indices used at that
step. `action` and `family` identify the final operation. RDKit sanitization,
single-component checks, a 2–80 heavy-atom range, and canonical deduplication
filter the candidate pool.

The default configuration selects over three rounds. Each round proposes from the
original training structures. The learned batch score is augmented by a small
coverage tie-breaker of `0.001 * coverage`. The encoder and teacher remain fixed
while the probe and selected-structure coverage are updated. A round can select a
batch with a negative predicted gain if it has the highest score available. New
molecules are not used recursively as source structures in later rounds.

## Labels and export interface

An RDKit target requires explicit oracle mode and is recomputed for every source
and generated structure. Other targets use calibrated teacher predictions or stay
missing with zero weight. All candidates retain the seven RDKit descriptors for
auxiliary supervision. The exporter recomputes conditioning descriptors from the
generated structure and writes graph files, SMILES strings, prompts, conditioning values, and a provenance CSV.

The repair probe includes the seven computed descriptors. For oracle tasks, the
corresponding target descriptor is therefore available as an input feature. The
internal reward measures the change in probe loss with direct access to the target descriptor. Assess downstream generation with a separate MolSPC evaluation.
