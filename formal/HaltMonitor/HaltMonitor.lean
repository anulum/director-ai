-- SPDX-License-Identifier: Apache-2.0
-- Commercial licence available
-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
-- © Code 2020–2026 Miroslav Šotek. All rights reserved.
-- ORCID: 0009-0009-3560-0851
-- Contact: www.anulum.li | protoscience@anulum.li
-- Director-Class AI — HaltMonitor entry (imports the library)

import HaltMonitor.Core
import HaltMonitor.Properties
import HaltMonitor.Monotonicity
import HaltMonitor.CoherenceScore

/-!
# HaltMonitor proof library

The library includes a rational model of scored-token streaming, its
threshold and emission theorems, and a separate model of coherence score
bounds under the input and weight constraints described in
`HaltMonitor.CoherenceScore`.
-/
