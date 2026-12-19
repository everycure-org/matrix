# Release Comparison Report

**New Release:** `v3.1.4-disease_list`

**Base Release:** `v3.1.0-disease_list`

**New Release File:** `gs://mtrx-us-central1-hub-dev-storage/kedro/data/core-entities/disease_list/v3.1.4/03_primary/release/ec-disease-list.parquet`

**Base Release File:** `gs://data.dev.everycure.org/data/01_RAW/disease_list/v3.1.0/ec-disease-list.parquet`

## Column Changes

### Added Columns
*No columns added*

### Removed Columns
*No columns removed*

## Row Changes

### Added Rows
**Total:** 0


### Removed Rows
**Total:** 47

**Examples (up to 10):**

| ID | Name |
|----|------|
| `MONDO:0020561` | Myxoid/round cell liposarcoma |
| `MONDO:0859690` | Malignant cystadenoma |
| `MONDO:0975834` | Immunodeficiency 128 |
| `MONDO:0979233` | Immunodysregulation with variable immunodeficiency and autoimmunity |
| `MONDO:0018433` | Acute myeloid leukemia with t(6;9)(p23;q34) |
| `MONDO:0850495` | Acute myeloid leukemia, t(1;22)(p13;q13) |
| `MONDO:0850115` | Early-onset obesity-hyperphagia-severe developmental delay syndrome |
| `MONDO:0021203` | Serous otitis media |
| `MONDO:0001213` | Serous glue ear |
| `MONDO:0002675` | Neurofibrosarcoma |

## Value Changes

### Summary by Column

| Column | Number of Changes |
|--------|-------------------|
| `anatomical_deformity` | 4 |
| `anatomical_id` | 1 |
| `anatomical_name` | 1 |
| `benign_malignant` | 1 |
| `core` | 4 |
| `deleted` | 4 |
| `harrisons_view` | 230 |
| `is_benign_tumour` | 2 |
| `is_glucose_dysfunction` | 2 |
| `is_infectious_disease` | 5 |
| `is_malignant_cancer` | 2 |
| `is_psychiatric_disease` | 2 |
| `level` | 4 |
| `mondo_top_grouping` | 69 |
| `mondo_txgnn` | 4 |
| `name` | 289 |
| `new_id` | 4 |
| `precancerous` | 4 |
| `speciality_breast` | 4 |
| `speciality_cardiovascular` | 4 |
| `speciality_chromosomal` | 4 |
| `speciality_connective_tissue` | 4 |
| `speciality_dermatologic` | 4 |
| `speciality_ear_nose_throat` | 4 |
| `speciality_endocrine` | 4 |
| `speciality_eye_and_adnexa` | 4 |
| `speciality_gastrointestinal` | 4 |
| `speciality_hematologic` | 4 |
| `speciality_immune` | 4 |
| `speciality_infection` | 4 |
| `speciality_metabolic` | 4 |
| `speciality_musculoskeletal` | 4 |
| `speciality_neoplasm` | 4 |
| `speciality_neurological` | 4 |
| `speciality_obstetric` | 4 |
| `speciality_poisoning_and_toxicity` | 4 |
| `speciality_psychiatric` | 4 |
| `speciality_renal_and_urinary` | 4 |
| `speciality_reproductive` | 4 |
| `speciality_respiratory` | 4 |
| `speciality_syndromic` | 4 |
| `strategically_viable` | 8 |
| `strategically_viable_assigned_by` | 6 |
| `supergroup` | 4 |
| `synonyms` | 323 |
| `txgnn` | 4 |
| `unmet_medical_need` | 2 |

### Examples by Column

*Up to 5 examples per column; full comparison for `deleted` column*

#### `anatomical_deformity`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `anatomical_id`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `MONDO:0002082` | `*None*` |

#### `anatomical_name`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `endocrine gland neoplasm` | `*None*` |

#### `benign_malignant`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `malignant` | `*None*` |

#### `core`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `deleted`
*(Full comparison of all changed values)*

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `True` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `True` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `True` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `True` |

#### `harrisons_view`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0012847` | Autosomal recessive congenital ichthyosis 6 | `integumentary_system_disorder\|hereditary_disease\|disorder_of_visual_system` | `integumentary_system_disorder\|hereditary_disease` |
| `MONDO:0035679` | Timothy syndrome type 2 | `syndromic_disease\|hereditary_disease` | `syndromic_disease\|hereditary_disease\|cardiovascular_disorder` |
| `MONDO:0014139` | Ehlers-danlos syndrome, spondylodysplastic type, 2 | `syndromic_disease\|hereditary_disease\|metabolic_disease\|disorder_of_development_or_morphogenesis` | `musculoskeletal_system_disorder\|syndromic_disease\|hereditary_disease\|connective_tissue_disorder\|m...` |
| `MONDO:0013000` | Porphyria due to ala dehydratase deficiency | `integumentary_system_disorder\|hereditary_disease\|digestive_system_disorder\|metabolic_disease\|endo...` | `hereditary_disease\|digestive_system_disorder\|metabolic_disease\|endocrine_system_disorder` |
| `MONDO:0020527` | Ectopic cushing syndrome | `syndromic_disease\|reproductive_system_disorder\|nervous_system_disorder\|endocrine_system_disorder` | `syndromic_disease\|endocrine_system_disorder` |

#### `is_benign_tumour`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |

#### `is_glucose_dysfunction`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |

#### `is_infectious_disease`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |
| `MONDO:0009842` | Immunodeficiency 108 with autoinflammation | `True` | `False` |

#### `is_malignant_cancer`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `True` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |

#### `is_psychiatric_disease`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |

#### `level`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `clinically_recognized` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `clinically_recognized` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `subgroup` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `exclude` | `*None*` |

#### `mondo_top_grouping`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0014336` | Intellectual disability-facial dysmorphism synd... | `disease_by_etiologic_mechanism\|disease_by_developmental_or_physiological_process` | `disease_by_etiologic_mechanism\|disease_by_developmental_or_physiological_process\|disease_by_body_...` |
| `MONDO:0100513` | Traf3 haploinsufficiency | `disease_by_etiologic_mechanism` | `disease_by_etiologic_mechanism\|disease_by_body_system_or_component` |
| `MONDO:0030872` | Frontotemporal dementia and/or amyotrophic late... | `disease_by_etiologic_mechanism\|disease_by_body_system_or_component` | `disease_by_etiologic_mechanism\|disease_by_developmental_or_physiological_process\|disease_by_body_...` |
| `MONDO:0029140` | Glycosylphosphatidylinositol biosynthesis defec... | `disease_by_etiologic_mechanism\|disease_by_developmental_or_physiological_process` | `disease_by_etiologic_mechanism\|disease_by_developmental_or_physiological_process\|disease_by_body_...` |
| `MONDO:0031002` | Baralle-macken syndrome | `disease_by_etiologic_mechanism` | `disease_by_etiologic_mechanism\|disease_by_developmental_or_physiological_process\|disease_by_body_...` |

#### `mondo_txgnn`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `other` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `other` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `other` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `other` | `*None*` |

#### `name`

| ID | Old Value | New Value |
|----|-----------|-----------|
| `MONDO:0012909` | `Skeletal defects, genital hypoplasia, and intellectual disability` | `Skeletal defects, genital hypoplasia, and impaired intellectual development` |
| `MONDO:0003707` | `Distal biliary tract carcinoma` | `Distal cholangiocarcinoma` |
| `MONDO:0014930` | `Intellectual disability, autosomal recessive 56` | `Intellectual developmental disorder, autosomal recessive 56` |
| `MONDO:0024542` | `Cerebellar ataxia, intellectual disability, and dysequilibrium syndrome 1` | `Cerebellar ataxia, impaired intellectual development, and dysequilibrium syndrome 1` |
| `MONDO:0011976` | `Lipodystrophy-intellectual disability-deafness syndrome` | `Lipodystrophy, generalized, with impaired intellectual development, deafness, short stature, and ...` |

#### `new_id`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `*None*` | `MONDO:0006639` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `*None*` | `MONDO:0007526` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `*None*` | `MONDO:0000607` |
| `MONDO:0001394` | obsolete chronic erythremia | `*None*` | `MONDO:0009891` |

#### `precancerous`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_breast`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_cardiovascular`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_chromosomal`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_connective_tissue`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `True` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_dermatologic`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `True` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_ear_nose_throat`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_endocrine`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `True` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_eye_and_adnexa`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_gastrointestinal`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_hematologic`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `True` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `True` | `*None*` |

#### `speciality_immune`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_infection`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_metabolic`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_musculoskeletal`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `True` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_neoplasm`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `True` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `True` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_neurological`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_obstetric`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_poisoning_and_toxicity`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_psychiatric`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_renal_and_urinary`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_reproductive`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_respiratory`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `speciality_syndromic`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `True` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `False` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `False` | `*None*` |

#### `strategically_viable`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0035838` | Idiopathic multicentric castleman disease | `True` | `False` |
| `MONDO:0002814` | obsolete adrenal carcinoma | `False` | `*None*` |
| `MONDO:0030308` | Immunodeficiency 82 with systemic inflammation | `False` | `True` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `False` | `*None*` |
| `MONDO:0044318` | Jansen de Vries syndrome | `False` | `True` |

#### `strategically_viable_assigned_by`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `not assigned` | `*None*` |
| `MONDO:0030308` | Immunodeficiency 82 with systemic inflammation | `not assigned` | `human` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `not assigned` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `not assigned` | `*None*` |
| `MONDO:0008876` | Bloom syndrome | `not assigned` | `human` |

#### `supergroup`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `neoplasm` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `NNNI` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `neoplasm` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `exclude` | `*None*` |

#### `synonyms`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0013000` | Porphyria due to ala dehydratase deficiency | `['porphyria of Doss'
 'porphyria due to delta-aminolevulinate dehydratase deficiency'
 'porphyria...` | `['porphyria of Doss'
 'porphyria due to delta-aminolevulinate dehydratase deficiency'
 'porphyria...` |
| `MONDO:0014274` | L-ferritin deficiency | `['L-ferritin deficiency, dominant and recessive' 'L-ferritin deficiency']` | `['LFTD' 'L-ferritin deficiency, dominant and recessive'
 'L-ferritin deficiency']` |
| `MONDO:0003707` | Distal cholangiocarcinoma | `['extrahepatic (distal) bile duct cancer' 'distal bile duct carcinoma'
 'distal bile duct cancer'...` | `['extrahepatic (distal) bile duct cancer' 'distal cholangiocarcinoma'
 'distal biliary tract carc...` |
| `MONDO:0020528` | Acth-dependent cushing syndrome | `["pituitary-dependent Cushing's disease"
 'corticotropin-dependent Cushing syndrome'
 'adrenocort...` | `['corticotropin-dependent Cushing syndrome'
 'adrenocorticotropic hormone-dependent Cushing syndr...` |
| `MONDO:0016002` | Ehlers-danlos syndrome, kyphoscoliotic type 1 | `['nevo syndrome'
 'kyphoscoliotic Ehlers-Danlos syndrome due to lysyl hydroxylase 1 deficiency'
 ...` | `['nevo syndrome'
 'kyphoscoliotic Ehlers-Danlos syndrome due to lysyl hydroxylase 1 deficiency'
 ...` |

#### `txgnn`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `adrenal_gland_disease\|cancer` | `*None*` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `inflammatory_disease\|metabolic_disorder` | `*None*` |
| `MONDO:0015758` | obsolete primary cutaneous T-cell lymphoma | `cancer\|autoimmune_diseases\|inflammatory_disease` | `*None*` |
| `MONDO:0001394` | obsolete chronic erythremia | `anemia\|metabolic_disorder` | `*None*` |

#### `unmet_medical_need`

| ID | Name | Old Value | New Value |
|----|------|-----------|-----------|
| `MONDO:0002814` | obsolete adrenal carcinoma | `23.25` | `nan` |
| `MONDO:0034021` | obsolete spondylodysplastic Ehlers-Danlos syndrome | `21.5` | `nan` |

## Null Values per Column

| Column | Base Release Null Count | New Release Null Count |
|--------|-------------------------|------------------------|
| `anatomical_deformity` | 22 | 26 |
| `anatomical_id` | 22602 | 22557 |
| `anatomical_name` | 22471 | 22428 |
| `benign_malignant` | 22524 | 22481 |
| `core` | 22 | 26 |
| `deleted` | 0 | 0 |
| `harrisons_view` | 55 | 59 |
| `id` | 0 | 0 |
| `is_benign_tumour` | 15975 | 15937 |
| `is_glucose_dysfunction` | 15886 | 15848 |
| `is_infectious_disease` | 22 | 26 |
| `is_malignant_cancer` | 15976 | 15938 |
| `is_psychiatric_disease` | 15992 | 15954 |
| `level` | 1868 | 1872 |
| `mondo_top_grouping` | 27 | 31 |
| `mondo_txgnn` | 22 | 26 |
| `name` | 0 | 0 |
| `new_id` | 23227 | 23176 |
| `precancerous` | 22 | 26 |
| `speciality_breast` | 22 | 26 |
| `speciality_cardiovascular` | 22 | 26 |
| `speciality_chromosomal` | 22 | 26 |
| `speciality_connective_tissue` | 22 | 26 |
| `speciality_dermatologic` | 22 | 26 |
| `speciality_ear_nose_throat` | 22 | 26 |
| `speciality_endocrine` | 22 | 26 |
| `speciality_eye_and_adnexa` | 22 | 26 |
| `speciality_gastrointestinal` | 22 | 26 |
| `speciality_hematologic` | 22 | 26 |
| `speciality_immune` | 22 | 26 |
| `speciality_infection` | 22 | 26 |
| `speciality_metabolic` | 22 | 26 |
| `speciality_musculoskeletal` | 22 | 26 |
| `speciality_neoplasm` | 22 | 26 |
| `speciality_neurological` | 22 | 26 |
| `speciality_obstetric` | 22 | 26 |
| `speciality_poisoning_and_toxicity` | 22 | 26 |
| `speciality_psychiatric` | 22 | 26 |
| `speciality_renal_and_urinary` | 22 | 26 |
| `speciality_reproductive` | 22 | 26 |
| `speciality_respiratory` | 22 | 26 |
| `speciality_syndromic` | 22 | 26 |
| `strategically_viable` | 22 | 26 |
| `strategically_viable_assigned_by` | 22 | 26 |
| `supergroup` | 22 | 26 |
| `synonyms` | 22 | 26 |
| `txgnn` | 425 | 428 |
| `unmet_medical_need` | 15886 | 15848 |
