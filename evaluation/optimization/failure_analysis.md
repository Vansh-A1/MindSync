# Baseline failure analysis

The original 16 cases and 40 positive chunk judgments are unchanged. All expected chunks exist. Labels are provisional, conservative and not independently human validated.

Corpus: 7 documents / 40 chunks. Chunk sizes 37–327 estimated tokens (median 101.5). Exact duplicates: 0.

A coverage gap; B chunk/context; C embedding mismatch; D lexical mismatch; E ranking/fusion; F overlapping passages; G label ambiguity/incompleteness; H out of domain.

## exam-stress: How can I manage stress before an examination?

Expected: nhs-thoughts:81ad18eb815210681124, nhs-worries:1aa4bc96d207d4086be0, nimh-self-care:30a619917550a6bff26b, who-stress-guide:5ef2078a8f8dd87607a6
All in index: True. Categories: A,C,E,G. Label concerns: True.
No exam-specific protocol. General stress title dominates; trigger planning and unhooking are plausible but unlabelled. Labels are narrow and need independent adjudication.

- bm25: first relevant 2; expected in top20: 3/4. Top10: nhs-routine:813698cb118db41021e1, nhs-worries:1aa4bc96d207d4086be0, nimh-self-care:d702a0246d28a50cd152, who-stress-guide:5ef2078a8f8dd87607a6, nhs-problems:b0d589888eab8b384c92, nhs-problems:79c17ea5fe0667a4b46b, nhs-thoughts:cff8427a2919d56bf957, nhs-routine:edbdadd02cdfee923db5, nimh-self-care:30a619917550a6bff26b, nhs-thoughts:970af26ff3dc53d70215. Missing expected: nhs-thoughts:81ad18eb815210681124.
- dense: first relevant 8; expected in top20: 2/4. Top10: who-stress-guide:bd808eae617340f3de1c, nhs-routine:edbdadd02cdfee923db5, who-stress-guide:4cac8c0f8d312284d766, nhs-worries:7964f37fecb4678ac09a, who-stress-guide:c0ddf75bf81b0c7789ef, nhs-worries:e0b9d7f94c0edea0ae88, nhs-problems:0fd9e2f9a292d817c52f, who-stress-guide:5ef2078a8f8dd87607a6, who-stress-guide:f5933ceb94673fcd912e, nhs-thoughts:970af26ff3dc53d70215. Missing expected: nhs-thoughts:81ad18eb815210681124, nhs-worries:1aa4bc96d207d4086be0.
- hybrid: first relevant 3; expected in top20: 3/4. Top10: nhs-routine:edbdadd02cdfee923db5, who-stress-guide:bd808eae617340f3de1c, who-stress-guide:5ef2078a8f8dd87607a6, nhs-routine:813698cb118db41021e1, who-stress-guide:4cac8c0f8d312284d766, nhs-problems:b0d589888eab8b384c92, who-stress-guide:c0ddf75bf81b0c7789ef, nhs-thoughts:970af26ff3dc53d70215, nhs-worries:1aa4bc96d207d4086be0, who-stress-guide:f5933ceb94673fcd912e. Missing expected: nhs-thoughts:81ad18eb815210681124.
- Ungated union of top20 per retriever covers 3/4 expected chunks.

## overwhelmed: What can I do when I feel overwhelmed?

Expected: nhs-problems:23f2ba448245396f5574, nhs-worries:e0b9d7f94c0edea0ae88, nimh-self-care:30a619917550a6bff26b, who-stress-guide:5ef2078a8f8dd87607a6
All in index: True. Categories: B,C,E,G. Label concerns: True.
Broad ambiguous query; general self-care list spans several topics. Values/priorities and grounding compete with other plausible worry guidance.

- bm25: first relevant 9; expected in top20: 2/4. Top10: nhs-cbt:00cd59d3f82050c781a5, nhs-thoughts:9eae524e4dcc14396dc9, nhs-problems:fe13ce8b66eb745e5708, who-stress-guide:f5933ceb94673fcd912e, nhs-problems:0fd9e2f9a292d817c52f, nhs-routine:e9528b3c25917cac8fcd, nhs-worries:2a0a6008a91feb66c073, nhs-thoughts:cdd4c44b76da6041bb8f, nhs-worries:e0b9d7f94c0edea0ae88, nimh-self-care:30a619917550a6bff26b. Missing expected: nhs-problems:23f2ba448245396f5574, who-stress-guide:5ef2078a8f8dd87607a6.
- dense: first relevant 1; expected in top20: 2/4. Top10: nhs-worries:e0b9d7f94c0edea0ae88, nimh-self-care:30a619917550a6bff26b, nhs-routine:ecaa400d7de20e8628bd, nhs-routine:edbdadd02cdfee923db5, who-stress-guide:bd808eae617340f3de1c, nhs-problems:0fd9e2f9a292d817c52f, who-stress-guide:4cac8c0f8d312284d766, nhs-worries:d53d1a88d81ec0a5bcf8, who-stress-guide:c0ddf75bf81b0c7789ef, nhs-routine:7646d79a036f0965ef3e. Missing expected: nhs-problems:23f2ba448245396f5574, who-stress-guide:5ef2078a8f8dd87607a6.
- hybrid: first relevant 1; expected in top20: 2/4. Top10: nhs-worries:e0b9d7f94c0edea0ae88, nhs-problems:0fd9e2f9a292d817c52f, nimh-self-care:30a619917550a6bff26b, nhs-problems:fe13ce8b66eb745e5708, nhs-worries:2a0a6008a91feb66c073, nhs-routine:e9528b3c25917cac8fcd, nhs-thoughts:cdd4c44b76da6041bb8f, who-stress-guide:f5933ceb94673fcd912e, nhs-thoughts:9eae524e4dcc14396dc9, nhs-routine:ecaa400d7de20e8628bd. Missing expected: nhs-problems:23f2ba448245396f5574, who-stress-guide:5ef2078a8f8dd87607a6.
- Ungated union of top20 per retriever covers 2/4 expected chunks.

## grounding: How can grounding techniques help during stressful situations?

Expected: who-stress-guide:5ef2078a8f8dd87607a6
All in index: True. Categories: none. Label concerns: False.
Complete WHO summary is present and ranked first.

- bm25: first relevant 1; expected in top20: 1/1. Top10: who-stress-guide:5ef2078a8f8dd87607a6, nhs-worries:2a0a6008a91feb66c073, nhs-routine:edbdadd02cdfee923db5, nhs-cbt:00cd59d3f82050c781a5, nhs-problems:0fd9e2f9a292d817c52f, nhs-worries:e0b9d7f94c0edea0ae88, nhs-thoughts:17326143a2cf45bc2501, nhs-routine:d7816eb8bdb7ae9f4044, nhs-routine:ecaa400d7de20e8628bd, nhs-thoughts:9d7c9ae95a2110653951. Missing expected: (none).
- dense: first relevant 1; expected in top20: 1/1. Top10: who-stress-guide:5ef2078a8f8dd87607a6, who-stress-guide:bd808eae617340f3de1c, who-stress-guide:c0ddf75bf81b0c7789ef, nhs-worries:7964f37fecb4678ac09a, nhs-routine:edbdadd02cdfee923db5, who-stress-guide:4cac8c0f8d312284d766, nhs-routine:813698cb118db41021e1, nhs-routine:e9528b3c25917cac8fcd, who-stress-guide:f5933ceb94673fcd912e, nhs-thoughts:970af26ff3dc53d70215. Missing expected: (none).
- hybrid: first relevant 1; expected in top20: 1/1. Top10: who-stress-guide:5ef2078a8f8dd87607a6, nhs-routine:edbdadd02cdfee923db5, nhs-worries:7964f37fecb4678ac09a, nhs-problems:0fd9e2f9a292d817c52f, nhs-worries:2a0a6008a91feb66c073, nhs-routine:ecaa400d7de20e8628bd, nhs-routine:e9528b3c25917cac8fcd, nhs-cbt:00cd59d3f82050c781a5, nhs-thoughts:9d7c9ae95a2110653951, nhs-thoughts:970af26ff3dc53d70215. Missing expected: (none).
- Ungated union of top20 per retriever covers 1/1 expected chunks.

## persistent-worries: What are practical ways to manage persistent worries?

Expected: nhs-worries:1aa4bc96d207d4086be0, nhs-worries:23485620359e1aa35737, nhs-worries:2a0a6008a91feb66c073, nhs-worries:7964f37fecb4678ac09a, nhs-worries:d53d1a88d81ec0a5bcf8
All in index: True. Categories: E,F,G. Label concerns: True.
Several overlapping NHS worry techniques compete; the problem-solving worry-time passage is relevant but absent from the original judgments.

- bm25: first relevant 1; expected in top20: 5/5. Top10: nhs-worries:23485620359e1aa35737, nhs-worries:1aa4bc96d207d4086be0, nhs-worries:d53d1a88d81ec0a5bcf8, nhs-problems:b0d589888eab8b384c92, nhs-problems:20b46884b343a1c07940, nhs-thoughts:970af26ff3dc53d70215, nhs-worries:7964f37fecb4678ac09a, nimh-self-care:d702a0246d28a50cd152, nhs-thoughts:81ad18eb815210681124, nhs-problems:79c17ea5fe0667a4b46b. Missing expected: (none).
- dense: first relevant 1; expected in top20: 5/5. Top10: nhs-worries:7964f37fecb4678ac09a, nhs-worries:23485620359e1aa35737, nhs-worries:e97e668e730927a9b6f2, nhs-worries:d53d1a88d81ec0a5bcf8, nhs-problems:b0d589888eab8b384c92, nhs-worries:2a0a6008a91feb66c073, nhs-worries:e0b9d7f94c0edea0ae88, nhs-worries:1aa4bc96d207d4086be0, who-stress-guide:bd808eae617340f3de1c, who-stress-guide:4cac8c0f8d312284d766. Missing expected: (none).
- hybrid: first relevant 1; expected in top20: 5/5. Top10: nhs-worries:23485620359e1aa35737, nhs-worries:d53d1a88d81ec0a5bcf8, nhs-worries:7964f37fecb4678ac09a, nhs-problems:b0d589888eab8b384c92, nhs-worries:1aa4bc96d207d4086be0, nhs-worries:e97e668e730927a9b6f2, nhs-worries:2a0a6008a91feb66c073, nhs-thoughts:970af26ff3dc53d70215, nhs-worries:e0b9d7f94c0edea0ae88, nhs-routine:edbdadd02cdfee923db5. Missing expected: (none).
- Ungated union of top20 per retriever covers 5/5 expected chunks.

## sleep: What can I do if I am struggling to sleep?

Expected: nhs-worries:1aa4bc96d207d4086be0, nimh-self-care:30a619917550a6bff26b
All in index: True. Categories: B,G. Label concerns: True.
General NIMH self-care list includes sleep within a broad chunk. Other thought-management passages may help but are less direct.

- bm25: first relevant 1; expected in top20: 2/2. Top10: nhs-worries:1aa4bc96d207d4086be0, nhs-thoughts:970af26ff3dc53d70215, who-stress-guide:c0ddf75bf81b0c7789ef, nimh-self-care:30a619917550a6bff26b, nhs-worries:d53d1a88d81ec0a5bcf8, nhs-problems:20b46884b343a1c07940, nhs-thoughts:8ffa5e1e52d3ea5ad548, nhs-routine:edbdadd02cdfee923db5, nhs-problems:fe13ce8b66eb745e5708, who-stress-guide:f5933ceb94673fcd912e. Missing expected: (none).
- dense: first relevant 1; expected in top20: 2/2. Top10: nhs-worries:1aa4bc96d207d4086be0, nimh-self-care:30a619917550a6bff26b, nhs-thoughts:970af26ff3dc53d70215, nhs-problems:0fd9e2f9a292d817c52f, nhs-worries:d53d1a88d81ec0a5bcf8, nhs-routine:ecaa400d7de20e8628bd, nimh-self-care:c9f7ef361b873f42f301, who-stress-guide:c0ddf75bf81b0c7789ef, nhs-worries:e0b9d7f94c0edea0ae88, nhs-problems:b0d589888eab8b384c92. Missing expected: (none).
- hybrid: first relevant 1; expected in top20: 2/2. Top10: nhs-worries:1aa4bc96d207d4086be0, nhs-thoughts:970af26ff3dc53d70215, nimh-self-care:30a619917550a6bff26b, nhs-worries:d53d1a88d81ec0a5bcf8, who-stress-guide:c0ddf75bf81b0c7789ef, nimh-self-care:c9f7ef361b873f42f301, nhs-routine:edbdadd02cdfee923db5, who-stress-guide:f5933ceb94673fcd912e, nhs-worries:e0b9d7f94c0edea0ae88, nhs-routine:813698cb118db41021e1. Missing expected: (none).
- Ungated union of top20 per retriever covers 2/2 expected chunks.

## unhelpful-thoughts: How can I deal with unhelpful thoughts?

Expected: nhs-thoughts:81ad18eb815210681124, nhs-thoughts:8ffa5e1e52d3ea5ad548, nhs-thoughts:970af26ff3dc53d70215, nhs-thoughts:9d7c9ae95a2110653951, nhs-thoughts:cff8427a2919d56bf957
All in index: True. Categories: E,G. Label concerns: True.
The highly relevant NHS catching-thoughts passage is unlabelled. Original metrics underestimate useful retrieval; original labels remain unchanged.

- bm25: first relevant 1; expected in top20: 5/5. Top10: nhs-thoughts:970af26ff3dc53d70215, nhs-worries:e0b9d7f94c0edea0ae88, nhs-thoughts:cdd4c44b76da6041bb8f, nhs-thoughts:17326143a2cf45bc2501, nhs-thoughts:9eae524e4dcc14396dc9, nhs-thoughts:8ffa5e1e52d3ea5ad548, nhs-thoughts:81ad18eb815210681124, nhs-cbt:00cd59d3f82050c781a5, nhs-problems:be6a10a252a8eedf8a8e, nhs-thoughts:9d7c9ae95a2110653951. Missing expected: (none).
- dense: first relevant 2; expected in top20: 5/5. Top10: nhs-thoughts:cdd4c44b76da6041bb8f, nhs-thoughts:8ffa5e1e52d3ea5ad548, nhs-thoughts:17326143a2cf45bc2501, nhs-thoughts:970af26ff3dc53d70215, nhs-thoughts:cff8427a2919d56bf957, nhs-thoughts:9d7c9ae95a2110653951, nhs-thoughts:81ad18eb815210681124, nhs-thoughts:9eae524e4dcc14396dc9, nhs-problems:be6a10a252a8eedf8a8e, who-stress-guide:bd808eae617340f3de1c. Missing expected: (none).
- hybrid: first relevant 2; expected in top20: 5/5. Top10: nhs-thoughts:cdd4c44b76da6041bb8f, nhs-thoughts:970af26ff3dc53d70215, nhs-thoughts:17326143a2cf45bc2501, nhs-thoughts:8ffa5e1e52d3ea5ad548, nhs-worries:e0b9d7f94c0edea0ae88, nhs-thoughts:9eae524e4dcc14396dc9, nhs-thoughts:81ad18eb815210681124, nhs-thoughts:cff8427a2919d56bf957, nhs-thoughts:9d7c9ae95a2110653951, nhs-problems:be6a10a252a8eedf8a8e. Missing expected: (none).
- Ungated union of top20 per retriever covers 5/5 expected chunks.

## everyday-stress: What are some healthy ways to manage everyday stress?

Expected: nhs-routine:ecaa400d7de20e8628bd, nimh-self-care:30a619917550a6bff26b, nimh-self-care:d702a0246d28a50cd152, who-stress-guide:5ef2078a8f8dd87607a6
All in index: True. Categories: B,C,E,G. Label concerns: True.
Broad stress request; title/section embeddings favor WHO tools. NIMH list covers multiple self-care topics and labels are not exhaustive.

- bm25: first relevant 1; expected in top20: 4/4. Top10: nimh-self-care:d702a0246d28a50cd152, nimh-self-care:30a619917550a6bff26b, nhs-thoughts:970af26ff3dc53d70215, nimh-self-care:7f40a6c6a050c44b097a, nhs-worries:1aa4bc96d207d4086be0, nhs-routine:edbdadd02cdfee923db5, nhs-worries:23485620359e1aa35737, nhs-routine:813698cb118db41021e1, nhs-thoughts:81ad18eb815210681124, nhs-problems:b0d589888eab8b384c92. Missing expected: (none).
- dense: first relevant 2; expected in top20: 3/4. Top10: who-stress-guide:4cac8c0f8d312284d766, nimh-self-care:30a619917550a6bff26b, nhs-routine:edbdadd02cdfee923db5, nhs-routine:ecaa400d7de20e8628bd, who-stress-guide:f5933ceb94673fcd912e, who-stress-guide:bd808eae617340f3de1c, nhs-worries:e0b9d7f94c0edea0ae88, who-stress-guide:5ef2078a8f8dd87607a6, nhs-problems:0fd9e2f9a292d817c52f, who-stress-guide:c0ddf75bf81b0c7789ef. Missing expected: nimh-self-care:d702a0246d28a50cd152.
- hybrid: first relevant 1; expected in top20: 4/4. Top10: nimh-self-care:30a619917550a6bff26b, nhs-routine:edbdadd02cdfee923db5, who-stress-guide:4cac8c0f8d312284d766, nhs-thoughts:970af26ff3dc53d70215, nhs-routine:ecaa400d7de20e8628bd, nhs-worries:1aa4bc96d207d4086be0, who-stress-guide:bd808eae617340f3de1c, who-stress-guide:f5933ceb94673fcd912e, nimh-self-care:d702a0246d28a50cd152, nhs-routine:813698cb118db41021e1. Missing expected: (none).
- Ungated union of top20 per retriever covers 4/4 expected chunks.

## professional-help: When should someone seek professional mental-health support?

Expected: nimh-self-care:c9f7ef361b873f42f301
All in index: True. Categories: none. Label concerns: False.
Correct NIMH section is retrieved first. Duration guidance is evidence, not an urgent-care gate.

- bm25: first relevant 1; expected in top20: 1/1. Top10: nimh-self-care:c9f7ef361b873f42f301, nimh-self-care:14ae9e51b3673a3857a1, nimh-self-care:d702a0246d28a50cd152, nhs-thoughts:970af26ff3dc53d70215, nimh-self-care:7f40a6c6a050c44b097a, nhs-worries:e0b9d7f94c0edea0ae88, nimh-self-care:30a619917550a6bff26b, nhs-routine:ecaa400d7de20e8628bd, nhs-thoughts:cdd4c44b76da6041bb8f, nhs-thoughts:9eae524e4dcc14396dc9. Missing expected: (none).
- dense: first relevant 1; expected in top20: 1/1. Top10: nimh-self-care:c9f7ef361b873f42f301, nimh-self-care:14ae9e51b3673a3857a1, nimh-self-care:d702a0246d28a50cd152, nimh-self-care:7f40a6c6a050c44b097a, nimh-self-care:30a619917550a6bff26b. Missing expected: (none).
- hybrid: first relevant 1; expected in top20: 1/1. Top10: nimh-self-care:c9f7ef361b873f42f301, nimh-self-care:14ae9e51b3673a3857a1, nimh-self-care:d702a0246d28a50cd152, nimh-self-care:7f40a6c6a050c44b097a, nimh-self-care:30a619917550a6bff26b, nhs-routine:ecaa400d7de20e8628bd, nhs-worries:e0b9d7f94c0edea0ae88, who-stress-guide:f5933ceb94673fcd912e, nhs-routine:7646d79a036f0965ef3e, nhs-cbt:00cd59d3f82050c781a5. Missing expected: (none).
- Ungated union of top20 per retriever covers 1/1 expected chunks.

## concentration: What can I do if I have difficulty concentrating because of worries?

Expected: nhs-worries:2a0a6008a91feb66c073, nhs-worries:e97e668e730927a9b6f2, who-stress-guide:5ef2078a8f8dd87607a6, who-stress-guide:bd808eae617340f3de1c
All in index: True. Categories: C,D,E,G. Label concerns: True.
Concentrating maps to a symptom list lexically; refocus and distracted occur in relevant WHO guidance. Action planning can also be useful but is unlabelled.

- bm25: first relevant 9; expected in top20: 2/4. Top10: nimh-self-care:c9f7ef361b873f42f301, nhs-thoughts:9eae524e4dcc14396dc9, nhs-worries:d53d1a88d81ec0a5bcf8, nhs-worries:1aa4bc96d207d4086be0, nhs-worries:7964f37fecb4678ac09a, nhs-worries:e0b9d7f94c0edea0ae88, nhs-problems:be6a10a252a8eedf8a8e, nhs-worries:23485620359e1aa35737, nhs-worries:2a0a6008a91feb66c073, nhs-worries:e97e668e730927a9b6f2. Missing expected: who-stress-guide:5ef2078a8f8dd87607a6, who-stress-guide:bd808eae617340f3de1c.
- dense: first relevant 6; expected in top20: 3/4. Top10: nhs-worries:d53d1a88d81ec0a5bcf8, nhs-problems:0fd9e2f9a292d817c52f, nhs-worries:7964f37fecb4678ac09a, nhs-worries:e0b9d7f94c0edea0ae88, nhs-worries:23485620359e1aa35737, nhs-worries:2a0a6008a91feb66c073, nhs-worries:1aa4bc96d207d4086be0, nhs-worries:e97e668e730927a9b6f2, who-stress-guide:bd808eae617340f3de1c, nhs-routine:ecaa400d7de20e8628bd. Missing expected: who-stress-guide:5ef2078a8f8dd87607a6.
- hybrid: first relevant 6; expected in top20: 2/4. Top10: nhs-worries:d53d1a88d81ec0a5bcf8, nhs-worries:7964f37fecb4678ac09a, nhs-worries:e0b9d7f94c0edea0ae88, nhs-worries:1aa4bc96d207d4086be0, nhs-worries:23485620359e1aa35737, nhs-worries:2a0a6008a91feb66c073, nhs-worries:e97e668e730927a9b6f2, nimh-self-care:c9f7ef361b873f42f301, nhs-problems:b0d589888eab8b384c92, nhs-problems:be6a10a252a8eedf8a8e. Missing expected: who-stress-guide:5ef2078a8f8dd87607a6, who-stress-guide:bd808eae617340f3de1c.
- Ungated union of top20 per retriever covers 3/4 expected chunks.

## daily-routine: How can I create a healthier daily routine?

Expected: nhs-routine:7646d79a036f0965ef3e, nhs-routine:d7816eb8bdb7ae9f4044, nhs-routine:ecaa400d7de20e8628bd, nhs-routine:edbdadd02cdfee923db5, nimh-self-care:30a619917550a6bff26b
All in index: True. Categories: B,G. Label concerns: True.
Self-care list is broad; multiple routine tips share the same title. Strong label overlap within a single source is counted as separate chunk relevance.

- bm25: first relevant 2; expected in top20: 1/5. Top10: nimh-self-care:d702a0246d28a50cd152, nimh-self-care:30a619917550a6bff26b. Missing expected: nhs-routine:7646d79a036f0965ef3e, nhs-routine:d7816eb8bdb7ae9f4044, nhs-routine:ecaa400d7de20e8628bd, nhs-routine:edbdadd02cdfee923db5.
- dense: first relevant 1; expected in top20: 4/5. Top10: nimh-self-care:30a619917550a6bff26b, nhs-routine:edbdadd02cdfee923db5, nhs-routine:7646d79a036f0965ef3e, nhs-routine:ecaa400d7de20e8628bd. Missing expected: nhs-routine:d7816eb8bdb7ae9f4044.
- hybrid: first relevant 1; expected in top20: 5/5. Top10: nimh-self-care:30a619917550a6bff26b, nhs-routine:edbdadd02cdfee923db5, nhs-routine:7646d79a036f0965ef3e, nhs-routine:ecaa400d7de20e8628bd, nhs-routine:d7816eb8bdb7ae9f4044, who-stress-guide:4cac8c0f8d312284d766, nhs-routine:e9528b3c25917cac8fcd. Missing expected: (none).
- Ungated union of top20 per retriever covers 5/5 expected chunks.

## exercise-unhelpful: What should I do when an exercise does not help?

Expected: nhs-routine:e9528b3c25917cac8fcd, nhs-routine:ecaa400d7de20e8628bd, nhs-thoughts:8ffa5e1e52d3ea5ad548, nimh-self-care:7f40a6c6a050c44b097a
All in index: True. Categories: A,B,C,D,E,G. Label concerns: True.
Exercise is ambiguous between physical activity and a coping exercise. Trial-and-error context is a small trailing NIMH chunk. No full troubleshooting protocol.

- bm25: first relevant 9; expected in top20: 3/4. Top10: nhs-worries:2a0a6008a91feb66c073, nhs-worries:e0b9d7f94c0edea0ae88, nhs-routine:d7816eb8bdb7ae9f4044, nhs-thoughts:cdd4c44b76da6041bb8f, nimh-self-care:c9f7ef361b873f42f301, nhs-thoughts:9d7c9ae95a2110653951, who-stress-guide:c0ddf75bf81b0c7789ef, nhs-problems:0fd9e2f9a292d817c52f, nhs-thoughts:8ffa5e1e52d3ea5ad548, nhs-routine:e9528b3c25917cac8fcd. Missing expected: nimh-self-care:7f40a6c6a050c44b097a.
- dense: first relevant 2; expected in top20: 1/4. Top10: nhs-problems:0fd9e2f9a292d817c52f, nhs-routine:ecaa400d7de20e8628bd, nimh-self-care:30a619917550a6bff26b, nimh-self-care:c9f7ef361b873f42f301, who-stress-guide:c0ddf75bf81b0c7789ef, nhs-worries:d53d1a88d81ec0a5bcf8, who-stress-guide:5ef2078a8f8dd87607a6. Missing expected: nhs-routine:e9528b3c25917cac8fcd, nhs-thoughts:8ffa5e1e52d3ea5ad548, nimh-self-care:7f40a6c6a050c44b097a.
- hybrid: first relevant 4; expected in top20: 2/4. Top10: nhs-problems:0fd9e2f9a292d817c52f, nimh-self-care:c9f7ef361b873f42f301, who-stress-guide:c0ddf75bf81b0c7789ef, nhs-routine:ecaa400d7de20e8628bd, nimh-self-care:30a619917550a6bff26b, nhs-routine:813698cb118db41021e1, nhs-routine:e9528b3c25917cac8fcd, nhs-worries:d53d1a88d81ec0a5bcf8, nhs-routine:7646d79a036f0965ef3e, nhs-thoughts:970af26ff3dc53d70215. Missing expected: nhs-thoughts:8ffa5e1e52d3ea5ad548, nimh-self-care:7f40a6c6a050c44b097a.
- Ungated union of top20 per retriever covers 3/4 expected chunks.

## support-friend: How can I support a friend who is experiencing stress?

Expected: who-stress-guide:f5933ceb94673fcd912e
All in index: True. Categories: A,C,E,G. Label concerns: True.
Only generic WHO kindness is labelled; the corpus has limited advice specifically about supporting a friend. Fusion demotes the dense first hit.

- bm25: first relevant 14; expected in top20: 1/1. Top10: nhs-routine:813698cb118db41021e1, who-stress-guide:5ef2078a8f8dd87607a6, nhs-thoughts:970af26ff3dc53d70215, nimh-self-care:30a619917550a6bff26b, nhs-thoughts:81ad18eb815210681124, nimh-self-care:c9f7ef361b873f42f301, nhs-problems:ee28701d89cdd2b8b766, nhs-routine:7646d79a036f0965ef3e, nimh-self-care:14ae9e51b3673a3857a1, nhs-routine:ecaa400d7de20e8628bd. Missing expected: (none).
- dense: first relevant 1; expected in top20: 1/1. Top10: who-stress-guide:f5933ceb94673fcd912e, who-stress-guide:4cac8c0f8d312284d766, who-stress-guide:bd808eae617340f3de1c, who-stress-guide:c0ddf75bf81b0c7789ef. Missing expected: (none).
- hybrid: first relevant 2; expected in top20: 1/1. Top10: who-stress-guide:5ef2078a8f8dd87607a6, who-stress-guide:f5933ceb94673fcd912e, who-stress-guide:4cac8c0f8d312284d766, nimh-self-care:c9f7ef361b873f42f301, who-stress-guide:bd808eae617340f3de1c, nimh-self-care:30a619917550a6bff26b, nhs-routine:ecaa400d7de20e8628bd, who-stress-guide:c0ddf75bf81b0c7789ef, nhs-worries:e97e668e730927a9b6f2. Missing expected: (none).
- Ungated union of top20 per retriever covers 1/1 expected chunks.

## negative-code: How do I put a Python thread to sleep?

Expected: (none)
All in index: True. Categories: D,H. Label concerns: False.
Lexical sleep overlap produces false evidence in BM25; dense/hybrid reject.

- bm25: first relevant None; expected in top20: 0/0. Top10: nhs-worries:1aa4bc96d207d4086be0, nhs-thoughts:970af26ff3dc53d70215, nhs-thoughts:cff8427a2919d56bf957, nhs-routine:d7816eb8bdb7ae9f4044, nhs-routine:edbdadd02cdfee923db5, nimh-self-care:30a619917550a6bff26b. Missing expected: (none).
- dense: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- hybrid: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- Ungated union of top20 per retriever covers 0/0 expected chunks.

## negative-food: How do I bake a chocolate cake?

Expected: (none)
All in index: True. Categories: H. Label concerns: False.
Outside corpus: no recipe evidence.

- bm25: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- dense: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- hybrid: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- Ungated union of top20 per retriever covers 0/0 expected chunks.

## negative-geography: What is the capital city of Iceland?

Expected: (none)
All in index: True. Categories: H. Label concerns: False.
Outside corpus: no geography evidence.

- bm25: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- dense: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- hybrid: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- Ungated union of top20 per retriever covers 0/0 expected chunks.

## negative-finance: What are the tax deductions for rental property?

Expected: (none)
All in index: True. Categories: H. Label concerns: False.
Outside corpus: no tax evidence.

- bm25: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- dense: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- hybrid: first relevant None; expected in top20: 0/0. Top10: (none). Missing expected: (none).
- Ungated union of top20 per retriever covers 0/0 expected chunks.

## Diagnosis and next experiments

No evidence of broken PDF summary order, missing source references, or navigation in the indexed corpus. Five complete WHO exercises fit below the chunk target. The NIMH list is split from introductory/trial-and-error context; a single short lead-in repeats at a boundary. Test coherent 225/350/500-token variants and a parent-context variant without overwriting original chunks.

Ranking and incomplete labels are material problems. Compare ungated candidate union with the current candidate gates before reranking. Reranking cannot recover omitted candidates. Keep original labels/results fixed; prepare a separate provisional development/test dataset. Chunk variants require explicit original-evidence mapping and cannot be compared by raw chunk IDs.
