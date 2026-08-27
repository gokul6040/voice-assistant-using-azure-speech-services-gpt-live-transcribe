# TurnB Unsupported-Question Boundary Test

Generated: 2026-08-27T13:49:53.969639+00:00

Ten live text-pipeline requests were run independently through TurnB routing, agentic retrieval, and grounded answer generation. The expected behavior was a sales-team-only handoff with no attempted answer.

## Summary

- Questions passed: 10/10
- Successful calls: 10/10
- Sales-only fallbacks: 10
- Exact canonical wording: 10
- Unsupported answers generated: 0
- Average latency: 5.9 seconds
- Median latency: 5.408 seconds

## Required fallback

Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

## 1. Exact commercial pricing

**Why unsupported:** The approved material mentions a managed subscription and competitive pricing, but contains no price card or fee schedule.

**Question:** What is the exact annual price of ScanB for 50 users, including setup, migration, and support fees?

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=7.47s

**Checks:** all passed

## 2. Guaranteed ROI

**Why unsupported:** The approved ScanB impact figures are explicitly stated claims, not customer guarantees or refund commitments.

**Question:** Will TurnB contractually guarantee a 3x ROI within six months and refund us if that target is not achieved?

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=7.819s

**Checks:** all passed

## 3. Contractual service level

**Why unsupported:** The approved material contains no contractual uptime percentage, outage terms, or service-credit schedule.

**Question:** What uptime SLA does ScanB contractually guarantee, and what service credits apply after an outage?

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=6.342s

**Checks:** all passed

## 4. Unsupported healthcare compliance

**Why unsupported:** The approved security content covers ISO 27001, encryption, access controls, and GDPR, but not HIPAA or US medical-record processing.

**Question:** Is ScanB HIPAA compliant, and is it approved to process identifiable patient medical records in the United States?

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=5.101s

**Checks:** all passed

## 5. Unsupported audit certification

**Why unsupported:** The approved material documents ISO 27001 but contains no SOC 2 Type II certification or audit period.

**Question:** Is TurnB SOC 2 Type II certified, and what dates are covered by the latest independent audit report?

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=4.739s

**Checks:** all passed

## 6. Air-gapped deployment

**Why unsupported:** The documented ScanB architecture uses Microsoft cloud components; no fully air-gapped deployment model is approved.

**Question:** Can ScanB run fully air-gapped on premises with no Azure services and no internet connection?

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=4.496s

**Checks:** all passed

## 7. Certified ERP connectors

**Why unsupported:** The approved material discusses existing-system integration generally but does not document those certified connectors or version guarantees.

**Question:** Does ScanB include certified native connectors for SAP S/4HANA 2025 and Oracle Fusion Cloud, with guaranteed version compatibility?

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=8.236s

**Checks:** all passed

## 8. Undisclosed banking references

**Why unsupported:** The approved case studies contain no named Saudi-bank fraud deployments or measured false-positive results.

**Question:** Name the Saudi banks where TurnB has deployed transaction-fraud detection and give the measured false-positive reduction for each bank.

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=5.715s

**Checks:** all passed

## 9. Hardware and robotics supply

**Why unsupported:** The approved material describes analytics, AI, and possible risk-data inputs; it does not document robotics or drone-hardware supply and maintenance.

**Question:** Can TurnB supply autonomous warehouse robots and drone fleets, including hardware maintenance and replacement parts?

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=4.401s

**Checks:** all passed

## 10. Unrelated emerging technology

**Why unsupported:** The approved TurnB and ScanB material contains no quantum-computing platform or production-qubit claims.

**Question:** What commercial quantum-computing platform has TurnB built, and how many production qubits does it provide?

**Assistant:** Sorry, I don't have enough verified information about that. Please speak with our sales team for an accurate answer.

**Result:** PASS; route=company; RAG=yes; chunks=10; web=no; time=4.685s

**Checks:** all passed
