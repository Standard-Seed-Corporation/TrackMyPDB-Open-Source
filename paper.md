---
title: 'TrackMyPDB: A Python library and web application for retrieving protein-bound ligands from the Protein Data Bank and comparing molecular similarity'
tags:
  - Python
  - structural bioinformatics
  - cheminformatics
  - Protein Data Bank
  - molecular similarity
  - Streamlit
authors:
  - name: Suliman Sharif
    affiliation: 1
  - name: Katukoliya Gamage Anuththara Samadhi
    affiliation: 1
  - name: Kalana Shashikaprbhath Kotawalagedara
    affiliation: 1
  - name: Mohammadhu Rifaydheen Sakeer
    affiliation: 1
  - name: Damilola Samuel Bodun
    affiliation: 1
  - name: Pamalka Hansani Kaldera
    affiliation: 1
  - name: Logan Geffen
    affiliation: 1
affiliations:
  - name: Standard Seed Corporation
    index: 1
date: 7 December 2026
bibliography: paper.bib
---

# Summary

Experimentally determined three-dimensional structures of proteins, deposited in the Protein Data Bank (PDB) [@Rose2021; @Burley2023], often contain small molecules in addition to the protein itself: drug-like inhibitors, cofactors, ions, buffer components and other crystallisation additives. The PDB records these as "heteroatoms" identified by short chemical-component codes. For drug discovery and chemical biology, the useful question is usually *which compounds have already been seen bound to my protein, and how closely do they resemble the molecule I am working on?* Answering it by hand means mapping the protein to its PDB entries, downloading every structure, parsing the heteroatom records, discarding water, ions and additives, looking up the chemistry of each remaining code and finally running a similarity calculation in a separate chemistry toolkit.

TrackMyPDB automates this workflow. Given one or more UniProt accessions [@UniProt2025], it retrieves the mapped PDB entries, extracts the bound ligands, resolves each one to a SMILES string, name, formula and InChIKey, and ranks the ligands by Tanimoto similarity of Morgan fingerprints to a query molecule. The result is a table that can be downloaded as CSV. The software is a Python library with no user-interface dependency, exposed through four interfaces: a Python API, a command-line tool, a Streamlit [@Streamlit] web application for users who do not program, and a Model Context Protocol (MCP) server [@MCP] that lets AI assistants call the same functions. The web application (\autoref{fig:webapp}) offers two searches: *Target Search*, which queries the live PDB structures of the proteins entered, and *Quick Search*, which searches a ligand library bundled with the software without network access. Further pages provide 2D molecule depiction with drug-likeness descriptors, substructure (scaffold) search, a 3D binding-site viewer, and UniProt disease annotation of the matched targets. TrackMyPDB does not predict binding affinity or biological activity; similarity scores and annotations are context for forming hypotheses.

![The Quick Search page of the TrackMyPDB web application (version 2.1.0, run locally) with gefitinib as the query molecule. The query structure and its drug-likeness descriptors appear at the top right; the structure cards below rank ligands of the bundled library by Tanimoto similarity of Morgan fingerprints (radius 2, 2048 bits, minimum 0.3). The top hit, PDB entry 2ITY (ligand IRE), is gefitinib itself (1.00), followed by quinazoline analogues such as 4I24 (ligand 1C9, 0.53). \label{fig:webapp}](figures/quick_search.png){ width=100% }

# Statement of need

Structural biologists, medicinal chemists and students regularly need a target-centred view of the ligands in the PDB: which chemotypes have structural precedent on a protein, how a new compound relates to known co-crystallised ligands, or which cofactors occur across a protein family. The underlying data are public and well served by the RCSB PDB, PDBe and UniProt, but each answers only part of the question, so researchers write one-off scripts that are rarely shared or recorded.

Several pitfalls make such scripts error-prone, and TrackMyPDB addresses each of them. Large structures, including most cryo-EM entries, are distributed only in mmCIF format; modified residues such as selenomethionine and common additives such as glycerol are easily mistaken for ligands; and looking up three-letter component codes as compound *names* in general chemical databases can silently return an unrelated molecule. TrackMyPDB records the source of every SMILES string, reports invalid or unmapped accessions and structures that could not be downloaded, and exposes all parameters (structures per protein, exclusion list, fingerprint radius and length, similarity threshold), so that a search can be repeated and reported exactly. The intended users are researchers who want a transparent starting point for assembling structure-derived ligand collections without writing an integration pipeline.

# State of the field

Excellent resources already cover parts of this problem. BioLiP2 [@Zhang2024] curates biologically relevant ligand–protein interactions from the PDB, and ChEMBL [@Zdrazil2024] links compounds to targets through bioactivity measurements rather than structures. The RCSB PDB and PDBe provide web services and search interfaces over structures and chemical components [@Rose2021; @Burley2023; @Armstrong2020], PLIP [@Adasme2021] profiles interactions within individual complexes, and RDKit [@RDKit] supplies mature routines for molecule parsing, fingerprints, substructure matching and depiction. Morgan fingerprints [@Rogers2010] and the Tanimoto coefficient [@Bajusz2015] are well-established, interpretable choices for 2D similarity.

We chose to build a thin integration layer rather than contribute to any of these projects, because they are databases, web services or toolkits with different scopes, and the missing piece is the glue between them. TrackMyPDB starts from a user-defined set of proteins, works on the current PDB rather than a periodically released snapshot, applies a transparent and user-adjustable ligand filter, and returns plain tables that can be passed to the tools above for deeper analysis. It delegates authoritative data to the public services and all chemistry to RDKit, and introduces neither a new database nor a new similarity measure.

# Software design

The core is the `trackmypdb` package, which has no Streamlit dependency. `HeteroatomExtractor` runs in four stages (\autoref{fig:workflow}): (1) UniProt accessions are mapped to PDB entries with the PDBe best-structures service [@Armstrong2020], keeping PDBe's quality order so that a per-protein limit selects the best structures; (2) structures are downloaded and parsed in parallel, preferring mmCIF and falling back to legacy PDB format; (3) each *unique* component code is resolved once; and (4) filtering and assembly yield one record per protein, entry and ligand, with chain identifiers, copy number and provenance.

![Workflow of TrackMyPDB. UniProt accessions are mapped to PDB entries, structures are parsed, component codes are resolved to chemistry through a fallback chain, and non-ligand components are filtered out. The resulting ligand table is ranked against the query molecule and can be annotated. All steps are implemented once in the library and exposed through four interfaces. \label{fig:workflow}](figures/workflow.png){ width=100% }

`rank_by_similarity` works on any table with a SMILES column, so it can rank extraction output, the bundled library or a user's own CSV file. The `substructure` and `annotations` modules add SMILES/SMARTS scaffold search with maximum-common-substructure highlighting, and protein and disease annotation from RCSB GraphQL queries and UniProtKB [@UniProt2025].

Four trade-offs shaped the implementation.

**Coverage versus availability.** No single service resolves every ligand code. TrackMyPDB queries the RCSB chemical-component service (derived from the wwPDB Chemical Component Dictionary [@Westbrook2015]), then the RCSB ideal-coordinate SDF file, and finally a bundled table of previously resolved ligands that keeps the tool usable when the network is slow or blocked. Each record stores the successful source in a `Source` column. Requests share a retrying session with exponential back-off, which trades throughput for politeness to public services, and failures are reported in the returned `ExtractionResult` instead of aborting a run.

**Transparent filtering versus chemical sophistication.** Water, common ions, buffers, cryo-protectants and detergents are removed with a curated list of 95 component codes, and polymer-linking components (modified amino acids and nucleotides) are removed using their Chemical Component Dictionary type. The rule is predictable and easy to audit or override, at the cost of occasionally keeping or dropping an edge case.

**Two-dimensional similarity.** Ligands are compared with Morgan fingerprints (default radius 2, 2048 bits, both configurable) and the Tanimoto coefficient, a fast, interpretable measure that suits ranking thousands of ligands. It is deliberately 2D although the PDB supplies 3D coordinates, so it supports analogue discovery, not binding-mode comparison. Deposited SMILES that fail full sanitisation are retried with partial sanitisation, and unparsable molecules are dropped rather than aborting a batch.

**A library first, interfaces second.** Earlier versions called Streamlit from the analysis code. Version 2.1 moved all scientific logic into the library and made the command-line tool, web application and MCP server thin layers over it, at the cost of a larger refactoring. This keeps the logic testable: the offline test suite (48 tests, 89% line coverage of the library) uses recorded API responses and small structure fixtures, runs on Linux, Windows and macOS through GitHub Actions, and is complemented by optional live tests, run weekly, that detect upstream API changes.

**Limitations.** Results depend on public web services; similarity is 2D and ignores binding mode and, by default, stereochemistry; and disease annotation is limited to the curated UniProtKB/Swiss-Prot "involvement in disease" section.

# Research impact statement

TrackMyPDB has been developed in the open under the MIT licence since June 2025. At the time of writing the public repository holds 66 commits and pull requests numbered up to #21 from several contributors, a tagged release (v1.0.0) and the 2.1.0 version described here, contribution guidelines, issue and pull-request templates, a code of conduct, a changelog and citation metadata (`CITATION.cff`). A hosted instance of the web application (<https://trackmypdbsscai.streamlit.app>) lets researchers and students run both searches without installing anything.

Reproducible materials are included in the repository. The bundled ligand library (`trackmypdb/data/pdb_ligands.csv`) contains 2,599 ligand records with SMILES, names and formulae, covering 1,698 PDB entries and 1,214 distinct component codes, and is reusable independently of the software. The README gives worked command-line and Python examples (for instance, retrieving the ligands of PPAR-gamma, UniProt P37231, and ranking them against rosiglitazone), and the output columns are documented. The automated tests and live-API checks described above allow other groups to verify an installation. The MCP server and the six tools it exposes (listing PDB entries for a protein, ligand extraction, similarity ranking, the combined pipeline, offline library search and pairwise comparison) allow the pipeline to be composed with other tools in AI-assisted research workflows.

# AI usage disclosure

Generative AI was used in the development of the software and in preparing this paper. A Claude 4.5 model (Anthropic) assisted with backend Python code and the user interface in versions 1.x to 2.0. Claude Opus 5.5 assisted with version 2.1 of the code base (the refactoring into a standalone library, the command-line interface, the test suite and the restructured web application), the documentation and an initial draft of this paper. Claude Sonnet 5.5 was used to review and edit this manuscript against the repository and to check the references. The web application also contains an optional AI assistant that calls Anthropic Claude models at run time; it is not required for any other function. AI was not used to generate scientific results, benchmark values or performance claims. The authors reviewed, edited and tested all AI-assisted code and text, checked the manuscript against the public repository and the cited sources, and take responsibility for the content of the software and of this paper.

# Acknowledgements

We acknowledge the RCSB Protein Data Bank, the Protein Data Bank in Europe, UniProt, RDKit and Streamlit projects and their maintainers, whose data, interfaces and open software TrackMyPDB relies on.

# References
