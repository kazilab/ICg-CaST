# Ethics and Limitations

ICg-CaST is for synthetic theory development, software testing, and benchmark
construction. It must not be used as a clinical diagnostic system, medical
device, individual risk predictor, chemical safety classifier, regulatory
carcinogenicity classifier, or substitute for toxicology and epidemiology.

## Synthetic Scope

Default workflows generate synthetic cohorts. A synthetic event label is not a
clinical outcome, and a synthetic exposure archetype is not evidence about a real
chemical.

## Claims to Avoid

Do not use outputs from this package to claim:

- A real person has elevated cancer risk.
- A real chemical is safe or unsafe.
- A model is clinically validated.
- Synthetic benchmark performance transfers to real biology.
- Counterfactual feature perturbations estimate real treatment effects.

## Local reference data

The [file readers](data_sources.md) accept local inputs. Ordinary runs work
without them. Use only material you are permitted to process. Record the
source, version, retrieval date, licence, transformations and limitations
alongside the [calibration provenance](calibration.md). Calibration changes
some simulator or graph inputs. The resulting cohorts remain synthetic.

Upload only synthetic cohorts in the [browser app](streamlit_app.md).
Keep participant records, controlled data and identifiers off shared
servers and out of published bundles. Review local paths in provenance and
CLI metadata before sharing them.

## Bias and Validity Risks

The simulated parameter values reflect modeling choices. They may overstate
mechanistic separability, omit confounding, compress tissue context, simplify
dose timing, and make omic readouts cleaner than real measurements. These risks
should be surfaced in model cards and manuscripts that use the package.
