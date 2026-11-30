Round-preserving syndrome extraction
====================================

Use this pass when the resource graph must retain successive data chains and
measurement layers. It accepts a Stim circuit alone. It does not need a code
tableau, logical boundary, coordinate convention, or fixed data-qubit set.

.. code-block:: python

    import stim
    from graphqomb.stim_glue import rewrite_syndrome_rounds, stim_circuit_to_pattern

    source = stim.Circuit.from_file("experiment.stim")
    result = rewrite_syndrome_rounds(source.without_noise())
    imported = stim_circuit_to_pattern(result.circuit)

Noise removal is an explicit caller decision. This pass preserves the ideal
instrument, not a circuit-level noise model or fault-distance guarantee.

Contract and boundary policy
----------------------------

Windows are defined by instruction boundaries after expanding ``REPEAT``.
``M``, ``MX``, and ``MY`` end a window and trigger an extraction attempt.
Other record-producing instructions, including ``MR`` variants, ``MPP``, pair
measurements, and ``MPAD``, flush the accumulated window unchanged, and so do
the ``T`` and ``T_DAG`` transport gates of the Clifford+T importer. Resets,
``TICK``, and annotations do not themselves split a window; instructions left
at circuit end are copied unchanged. A multi-target measurement instruction
is one boundary. If a QEC round reads X and Z checks in separate instructions,
those instructions end separate windows, which can limit extraction coverage.
With ``interacting_probes=True`` a window that the default rule rejects is
analyzed together with the single-qubit readouts that directly follow it; see
`Interacting probes`_. ``rewritten_rounds`` counts rewritten windows, not
inferred QEC rounds.

An extraction window ends at a single-qubit measurement instruction. Candidate
probe lifetimes have an explicit reset inside that window, are measured at its
end, and have no further quantum use before another reset or circuit end.
All other coordinates are treated as arbitrary quantum inputs to the window.
The policy permits discarding the candidate probes' terminal states; it does
not infer a user's intended logical subsystem from detector annotations.

An accepted rewrite preserves the outcome-conditioned quantum map on every
remaining coordinate, together with every measurement record. In particular:

* Data preparation and readout remain actual operations.
* No known initial data stabilizer, detector parity, or previous-round outcome
  is used to delete a later check measurement.
* The same Pauli check in two rounds remains two MPP measurements.
* Native MPP instructions are retained, including their existing layer boundaries.
* ``M`` remains nondemolition. There is no ``M`` to ``MR`` replacement.
* Record-controlled Pauli gates are retained, with record references remapped.
  The ordinary graph importer lowers them into ``xflow``/``zflow``.
* Coordinate targets for eliminated probes are removed only when no operation
  or Pauli-target observable anywhere in the rewritten circuit references
  that qubit ID. IDs reused in retained lifetimes and originally coordinate-only
  wires keep their coordinates. This prevents eliminated probes from becoming
  isolated graph outputs. Record references and ``MPAD`` bits do not keep a
  quantum wire alive.

An arbitrary logical-channel compiler still requires logical boundary metadata.
This restricted pass instead exposes a structural, local discard policy. A
quantum output on an eliminated probe is explicitly outside its contract.

Constructive deletion rule
--------------------------

This section and the next describe the default rule. `Interacting probes`_
describes the windows that ``interacting_probes=True`` rewrites in addition.

The unitary body is factored algebraically as

.. math::

    U = L_A\,\Phi_A\,\left(\prod_a C_a(P_a)\right)V_D.

``V_D`` contains the retained data Clifford gates. ``L_A`` contains local probe
Cliffords. Each probe's interactions must share a single control axis in its
preparation coordinates. Moving data gates to ``V_D`` conjugates the accumulated
``P_a``. Exchanging controlled Paulis on different probes contributes a ``CZ``
to ``Phi_A`` when their data factors anticommute. Multiplying Pauli strings
retains their full complex phase, including minus signs.

The deletion rule applies when ``Phi_A`` cancels, each nontrivial ``P_a`` is
Hermitian, the final products commute, and each pulled-back readout matches
the prepared probe axis up to sign and is transverse to its control axis.
For each outcome its data Kraus operator is then the signed Pauli projector,
times the retained ``V_D``. The probe can be replaced by that MPP without any
channel-equivalence search. Probes are measured before any mixed data readout;
``record_map`` records the necessary permutation of source records. All
``DETECTOR``, ``OBSERVABLE_INCLUDE``, and feedback references are remapped.

The default rule does not call ``flow_generators`` or compare a candidate
channel against the source at runtime. Independent tests compare dense branch
Choi operators, including arbitrary data inputs, interleaved anticommuting
couplings, signed measurements, and residual quantum action.

Scope and retained blocks
-------------------------

Currently, probe interactions use ``CX``, ``CY``, or ``CZ`` with compatible
one-qubit Clifford frames. Under the default rule, probe-to-probe
interactions, changing control axes, uncancelled probe phases, trivial or
non-Hermitian data products, and a readout requiring a residual quantum
correction retain the original block.
Classical control inside a candidate window also retains that block. This
does not prevent the ordinary importer from handling the retained feedback.
Clifford feedforward is outside the supported scope.

For example, ``RX 1; CZ 1 0; S 1; MX 1`` is retained: its random outcome also
leaves ``S_DAG`` and a conditional ``Z`` on data. It cannot be replaced by just
a random bit. Special logical-Y transition windows may similarly stay in
gate form while ordinary extraction windows become MPPs.

This pass changes the implementation of measurements, not necessarily the
total number of graph vertices. The graph backend's MPP foliation may require
more vertices than its direct Clifford-gate construction. Compare complete
graph construction, not just the number of removed probe lifetimes.

The implementation flattens repeats, uses packed Stim Pauli strings per probe,
and checks pairwise commutation within each window. Its storage includes the
flattened input and output; it is not a bounded-memory streaming interface.

Interacting probes
------------------

``rewrite_syndrome_rounds(circuit, interacting_probes=True)`` also rewrites
windows whose probes interact with each other or change their control axis.
An example is superdense extraction, where the two probes of a plaquette
share a Bell pair and measure its X product and its Z product:

.. code-block:: python

    source = stim.Circuit("""
        RX 2
        R 3
        CX 2 3
        CX 0 2 1 3
        CX 2 0 3 1
        CX 2 3
        M 3
        MX 2
    """)
    result = rewrite_syndrome_rounds(source, interacting_probes=True)

The result measures ``MPP Z0*Z1 X0*X1`` and then applies ``CX rec[-2] 1``.
The default rule keeps this window, because its probes interact.

A window is first tried with the default rule. If that rule rejects it, the
window is analyzed together with the single-qubit readouts that directly
follow its first readout, with only annotations between them. The two
readout instructions above therefore belong to one window. The analysis reads
the stabilizer flows of the window with ``stim.Circuit.flow_generators``:

* Each probe record must be a Pauli product of the window input. These
  products become the ``MPP`` instructions, emitted before the retained data
  operations of the window.
* The remaining action must be the retained data operations followed by Pauli
  gates controlled by the probe records. These are emitted as
  record-controlled ``CX`` and ``CZ`` gates, which the importer lowers into
  ``xflow``/``zflow``.
* The rewrite is emitted only if ``stim.Circuit.has_all_flows`` confirms that
  its flow generators are flows of the source window and conversely. Both
  circuits then generate the same flow group, so the rewrite preserves the
  same instrument.

Every emitted ``MPP`` and every retained readout keeps the tag of the readout
instruction it comes from, as under the default rule.

A window outside this form is copied unchanged, and ``retained_reasons``
names the reason. Two cases to know:

* A probe with a deterministic record is not extracted.
* A data reset in the same window as the extraction retains the window. The
  products are emitted at the window input, before the reset, and are then
  not Pauli products of that input. In a memory experiment whose first round
  shares its window with the data resets, that round stays in gate form and
  the later rounds are rewritten. A boundary between the data resets and the
  first round, such as an ``MPAD`` instruction, lets the first round be
  rewritten as well. The default rule has no such limit, because it emits its
  products after the retained operations.

Target order
------------

The targets of each emitted ``MPP`` are listed in the order in which its
probe interacts with the data qubits, so ``R 4; CX 2 4; CX 0 4; CX 3 4;
CX 1 4; M 4`` becomes ``MPP Z2*Z0*Z3*Z1``. With ``interacting_probes=True``,
where several probes measure one product, the order is that in which the
data qubits first share a gate with any probe of the window. A factor that
only a data gate moved onto its qubit follows these in ascending qubit order.

The importer reads the target order as the order of the legs of the product
in ``StimImportIR.mpp_legs``. It does not schedule them in that order; see
the importer's section on entanglement order. The rewrite preserves the
ideal instrument of the window. It does not preserve the way a fault spreads
in the source extraction circuit, where the probe is a physical qubit.

Migration from the previous rewriter
-------------------------------------

The old ``rewrite_to_mpp`` API and its flow-generator-based contraction engine
have been removed. Use ``rewrite_syndrome_rounds(source).circuit`` as the
importer input. There is no ``foliation_circuit`` or global classical normal
form: the supported local rewrites retain the remaining quantum instrument,
and unsupported windows remain in gate form. If an application needs the
terminal states of candidate probes, import its original Stim circuit directly.

API
---

.. autofunction:: graphqomb.stim_glue.rewrite_syndrome_rounds

.. autoclass:: graphqomb.stim_glue.RoundRewriteResult
   :members:
