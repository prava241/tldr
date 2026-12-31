from pypdf import PdfReader
from pydantic import BaseModel, TypeAdapter, ConfigDict, create_model
from enum import Enum
from openai import AsyncOpenAI
import asyncio
import math
import json
import re
from collections import defaultdict
from typing import get_args
import os
from pathlib import Path

# load env vars
_env_path = Path(__file__).with_name(".env")
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))

sail_api_key = os.environ.get("SAIL_API_KEY")
if not sail_api_key:
    raise RuntimeError("SAIL_API_KEY is not set: add it to .env or export it")

reader = PdfReader("endocrine_doc.pdf")
def get_contents(start_page, end_page):
    contents = ""
    for page_num in range(start_page, end_page):
        contents += reader.get_page(page_num).extract_text() + "\n"
    return contents
NUM_PAGES = len(reader.pages)

# 0-based page indices: main text is 12-168, the bibliography is 169-221 (no facts, only citations),
# and the annexes (history, methodology, EU list of identified EDCs) run from 222 to the end
REFERENCES_START, REFERENCES_END = 169, 222
ALL_CONTENTS = get_contents(12, REFERENCES_START) + get_contents(REFERENCES_END, NUM_PAGES)
print("Read all contents.")


### Type Definitions
class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

class Chemical(FrozenModel):
    name : str
    formula : str

class EcStatus(str, Enum):
    lower = "lower"
    middle = "middle"
    upper = "upper"
    all = "all"
    none = "none"

class Gender(str, Enum):
    male = "male"
    female = "female"
    none = "none"

class Age(str, Enum):
    child = "child"
    adolescent = "adolescent"
    adult = "adult"
    elderly = "elderly"
    youth = "youth" # children and adolescents
    non_adult = "non adult" # children, adolescents, and elderly
    all_adult = "all adult" # adults and elderly
    none = "none"

class Reproductive(str, Enum):
    pregnant = "pregnant"
    breastfeeding = "breastfeeding"
    menstruating = "menstruating"
    postmenstrual = "post-menstrual"
    any = "any"
    pregnant_or_breastfeeding = "pregnant or breastfeeding"
    not_pregnant_or_breastfeeding = "not pregnant or breastfeeding"
    none = "none"

class Demographic(FrozenModel):
    is_human : bool
    location : str
    economic_status : EcStatus
    occupation : str
    gender : Gender
    age : Age
    reproductive_status : Reproductive
    description : str

class BodySystem(str, Enum):
    resp = "respiratory system"
    dig = "digestive system"
    circ = "circulatory system"
    uri = "urinary system"
    integ = "integumantary system"
    skel = "skeletal system"
    musc = "muscular system"
    endo = "endocrine system"
    exo = "exocrine system"
    lymph = "lymphatic system"
    cns = "central nervous system"
    pns = "peripheral nervous system"
    mrepr = "male reproductive system"
    frepr = "female reproductive system"
    imm = "immune system"

class Severity(str, Enum):
    low = "low" 
    moderate = "moderate" 
    high = "high"
    severe = "severe"

class Disruption(FrozenModel):
    body_system : BodySystem
    demographic : Demographic
    description : str
    severity : Severity

class Source(FrozenModel):
    name : str
    is_company : bool
    is_public_good : bool
    description : str

class Pathway(FrozenModel):
    body_system : BodySystem
    mechanism : str

class Evidence(FrozenModel):
    artifact : str # specific paper or study
    author : str
    claim : str # what is this evidence claiming
    year : int

class Regulator(FrozenModel):
    name : str
    jurisdiction : str
    purpose : str

class Regulation(FrozenModel):
    rule : str
    year : int

class ChemicalFact(FrozenModel):
    chemical : Chemical
    primary_use : str
    chemical_property : str

class ChemicalDisruptionFact(FrozenModel):
    chemical : Chemical
    disruption : Disruption

class ChemicalSourceFact(FrozenModel):
    chemical : Chemical
    source : Source

class DisruptionDemographicFact(FrozenModel):
    disruption : Disruption
    demographic : Demographic

class DemographicExposureFact(FrozenModel):
    source : Source
    demographic : Demographic
    pathway : Pathway

class ChemicalRegulationFact(FrozenModel):
    chemical : Chemical
    regulator : Regulator
    regulation : Regulation

class SourceRegulationFact(FrozenModel):
    source : Source
    regulator : Regulator
    regulation : Regulation

class Fact(FrozenModel):
    fact : ChemicalFact | ChemicalDisruptionFact | ChemicalSourceFact | DisruptionDemographicFact | DemographicExposureFact | ChemicalRegulationFact | SourceRegulationFact
    summary : str
    evidence : Evidence

def model_to_string(model):
    model_string = f"Model: {model.__name__}, Fields: {[(name, field.annotation) for (name, field) in model.model_fields.items()]}\n"
    return model_string

tracked_entities = [Chemical, Disruption, Source, Demographic, Pathway, Regulator, Regulation, Evidence]
fact_types = get_args(Fact.model_fields["fact"].annotation)


### Process document

client = AsyncOpenAI(
    base_url="https://api.sailresearch.com/v1",
    api_key=sail_api_key,
)

async def make_request(adapter, schema_name, prompt, attempts=3):
    schema = adapter.json_schema()
    # the json_schema format only constrains tokens: without being told, the model may plan a
    # markdown answer, then pad with whitespace and emit an empty result. so say it explicitly.
    prompt = f"""{prompt}

    OUTPUT FORMAT: respond with ONLY JSON, no prose and no markdown. It must conform to this
    JSON schema (enum fields must use one of the listed values):
    {json.dumps(schema)}
    """
    for attempt in range(1, attempts + 1):
        try:
            response = await client.responses.create(
                model="thinkingmachines/Inkling-2-Mini",
                input=prompt,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    }
                }
            )
            return adapter.validate_json(response.output_text)
        except Exception as e: 
            if attempt == attempts:
                raise
            print(f"{schema_name}: attempt {attempt} failed ({type(e).__name__}: {str(e)[:150]}), retrying")
            await asyncio.sleep(2 ** attempt)

# extract facts from a single page
async def extract_facts_chunk(chunk_num, chunk):
    tracked_entities_str = "\n".join(model_to_string(model) for model in tracked_entities)
    fact_types_str = "\n".join(model_to_string(model) for model in fact_types)
    prompt = f"""
    I want to deeply understand the information provided in this document: 
    State of the Science of Endocrine-Disrupting Chemicals 2026
    Written by the World Health Organization

    My goal is to understand: 
    - all chemicals and chemical families of interest, 
    - how they are disrupting public health at an individual and population scale,
    - where these chemicals are coming from (what industries or companies),
    - how they are being exposed to humans, animals, and the environment,
    - what regulatory bodies are responsible for controlling both the sources and public consumption

    I have defined the following types to model the information in the document:
    {tracked_entities_str}

    I have defined the following types of facts that I would like to collect:
    {fact_types_str}
    Here is the union fact type: {model_to_string(Fact)}

    Read this section and extract all facts present. The facts will later be deduplicated, so construct
    facts and entities in a standardized format. Facts should ideally be supported by evidence, from a 
    source referenced by the central document.

    {chunk}
    """

    print(f"Dispatched request for chunk {chunk_num}.")

    adapter = TypeAdapter(list[Fact])
    facts = await make_request(adapter, "facts_list", prompt)
    if not facts:  # empty results are usually a model failure, not an empty section: try once more
        print(f"Chunk {chunk_num} returned 0 facts, retrying once.")
        facts = await make_request(adapter, "facts_list", prompt)

    print(f"Received {len(facts)} facts from chunk {chunk_num}")
    return facts

async def extract_facts(num_chunks = 20, overlap = 200):
    N = len(ALL_CONTENTS)
    chunk_step = math.ceil(N/num_chunks)
    chunks = [
        ALL_CONTENTS[max(0, i*chunk_step - overlap) : min(N, (i+1)*chunk_step + overlap)] 
        for i in range(num_chunks)
    ]
    results = await asyncio.gather(*(
        extract_facts_chunk(chunk_num, chunk) for chunk_num, chunk in enumerate(chunks)
    ))
    return results

# given a list of inputs, a list of hash functions that can be used to group inputs
# and a way to merge information from two equivalent inputs 
# return a map from element to representative
def hash_dedup(inputs, hashes, merge):
    dicts = [defaultdict(list) for _ in hashes]
    inv_dicts = [{} for _ in hashes]

    for input in inputs:
        for d_dict, hash, inv_dict in zip(dicts, hashes, inv_dicts):
            d_dict[hash(input)].append(input)
            inv_dict[input] = hash(input)
    
    mapping = {} # input -> representative element
    for input in inputs:
        if input in mapping:
            continue
        reachable = set()
        # assuming equivalence is transitive
        # e.g. two chemicals that share either the same name or same formula
        to_visit = [input]
        while to_visit:
            next_input = to_visit.pop()
            if next_input in reachable:
                continue
            reachable.add(next_input)
            for d_dict, inv_dict in zip(dicts, inv_dicts):
                hash = inv_dict[next_input]
                neighbors = d_dict[hash]
                for neighbor in neighbors:
                    if neighbor not in reachable:
                        to_visit.append(neighbor)
        rep = merge(reachable)
        for element in reachable:
            mapping[element] = rep
    
    return mapping

# given a list of inputs, return a mapping from each input to its representative
async def llm_dedup(elements, model):
    elements = list(elements)  # indices refer to this list
    if len(elements) < 2:
        return {e: e for e in elements}

    # per-type response schema: {"groups": [{"members": [int], "representative": <model>}]}
    Group = create_model(f"{model.__name__}Group", __base__=FrozenModel,
                         members=(list[int], ...), representative=(model, ...))
    Result = create_model(f"{model.__name__}Dedup", __base__=FrozenModel,
                          groups=(list[Group], ...))

    elements_str = "\n".join(f"index {i}: {e.model_dump_json()}" for i, e in enumerate(elements))
    prompt = f"""
    You are given a list of {len(elements)} elements of type {model.__name__}.
    Here is a description of the type: {model_to_string(model)}
    Here is the list of elements:
    {elements_str}

    Two elements are duplicates if their categorical attributes (bool, int, enum, etc) are the same
    and their string attributes contain semantically similar information. Equivalence is mostly transitive,
    use your best judgement.

    Return `groups`: one entry per set of 2 or more duplicate elements, where `members` is the list of
    their indices and `representative` is a single element that consolidates the information from all of them.
    Each index may appear in at most one group. Elements with no duplicates should not appear in any group.
    """
    result = await make_request(TypeAdapter(Result), f"{model.__name__}_dedup", prompt)

    mapping = {e: e for e in elements}  # default: every element represents itself
    for group in result.groups:
        for i in group.members:
            if 0 <= i < len(elements):  # ignore out-of-range indices from the model
                mapping[elements[i]] = group.representative
    return mapping

# entities with different categorical fields are never duplicates
def categorical_key(e):
    key = []
    for name, value in e:
        if isinstance(value, BaseModel):
            key.append((name, categorical_key(value)))
        elif isinstance(value, (bool, int, Enum)):
            key.append((name, value))
    return tuple(key)

# facts about different entities are never duplicates
def fact_entity_key(fact):
    return tuple((name, value) for name, value in fact.fact if isinstance(value, BaseModel))

# split elements by key, dedup only partitions with 2 or more elements
async def partitioned_dedup(elements, model, key):
    partitions = defaultdict(list)
    for e in elements:
        partitions[key(e)].append(e)
    mapping = {e: e for e in elements}
    multi = [p for p in partitions.values() if len(p) >= 2]
    for partition_map in await asyncio.gather(*(llm_dedup(p, model) for p in multi)):
        mapping.update(partition_map)
    return mapping

# cheap name normalization for chemicals before the LLM sees them
def _normalize(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())

_TRAILING_PAREN = re.compile(r"\s*\(([^()]*)\)\s*$")

def chemical_name_key(c):
    # "Bisphenol-A" and "bisphenol A (BPA)" -> "bisphenol a"
    return _normalize(_TRAILING_PAREN.sub("", c.name)) or _normalize(c.name)

def chemical_abbrev_key(c):
    # "Bisphenol A (BPA)" -> "bpa", which matches a chemical named just "BPA"
    abbrev = _TRAILING_PAREN.search(c.name)
    return _normalize(abbrev.group(1)) if abbrev and _normalize(abbrev.group(1)) else chemical_name_key(c)

def pick_chemical(group):
    # prefer a known formula, then the longest (most descriptive) name; name breaks ties deterministically
    # a real formula looks like "C15H16O2" or "Hg", placeholders like "unknown" or "not specified in text" don't
    known = lambda c: re.fullmatch(r"[A-Z][A-Za-z0-9()\[\]·.+-]*", c.formula.strip()) is not None
    return max(group, key=lambda c: (known(c), len(c.name), c.name))

# entity types to dedup (Evidence is left as extracted: each fact's evidence is mostly unique)
dedup_entities = [t for t in tracked_entities if t is not Evidence]

# consolidate facts
async def consolidate_facts(facts):
    # mapping from entity to facts containing it
    all_entities = {}
    for t in dedup_entities:
        all_entities[t] = []
    for fact in facts:
        base_fact = fact.fact
        for _, value in base_fact:
            t = type(value)
            if t in all_entities:
                all_entities[t].append(value)
    # drop exact duplicates, keeping first-seen order (so indices are stable for mapping back)
    all_entities = {t: list(dict.fromkeys(v)) for t, v in all_entities.items()}

    # merge chemicals whose names normalize to the same thing, then only send one per merged group to the LLM
    chemical_premap = hash_dedup(all_entities[Chemical], [chemical_name_key, chemical_abbrev_key], pick_chemical)
    all_entities[Chemical] = list(dict.fromkeys(chemical_premap.values()))

    # within each bucket I want to dedup the entities, split by categorical fields
    entity_maps = await asyncio.gather(*(partitioned_dedup(all_entities[t], t, categorical_key) for t in dedup_entities))
    maps = dict(zip(dedup_entities, entity_maps))
    # compose: original chemical -> name-normalized representative -> LLM representative
    maps[Chemical] = {c: maps[Chemical].get(rep, rep) for c, rep in chemical_premap.items()}

    def map_fact(fact):
        base_fact = fact.fact
        fact_t = type(base_fact)
        updates = {}
        for field, value in base_fact:  # iterating a model gives (name, value) with real objects
            t = type(value)
            if t in maps:
                updates[field] = maps[t].get(value, value)
        mapped_base_fact = base_fact.model_copy(update=updates)
        fact = fact.model_copy(update={"fact" : mapped_base_fact})
        return fact_t, fact

    mapped_facts = defaultdict(set) # fact type to list of facts
    for fact in facts:
        t, mapped_fact = map_fact(fact)
        mapped_facts[t].add(mapped_fact)

    fact_types_present = list(mapped_facts)
    fact_maps = await asyncio.gather(*(partitioned_dedup(mapped_facts[t], Fact, fact_entity_key) for t in fact_types_present))
    facts = {fact_type : set(fact_map.values()) for fact_type, fact_map in zip(fact_types_present, fact_maps)}
    return facts

class Pick(FrozenModel):
    index : int  # index of the chosen candidate, in the list shown to the model

def _render(candidate):
    return candidate if isinstance(candidate, str) else candidate.model_dump_json()

# one LLM call: the index (into candidates) of the candidate that best matches the criteria in prompt
async def pick_best(candidates, prompt):
    if len(candidates) == 1:  # nothing to compare
        return 0
    listing = "\n".join(f"index {i}: {_render(c)}" for i, c in enumerate(candidates))
    full_prompt = f"""
    {prompt}

    Here are {len(candidates)} candidates:
    {listing}

    Compare all of them against the criteria above, and return `index`: the index of the
    single candidate that best matches the criteria.
    """
    result = await make_request(TypeAdapter(Pick), "pick_best", full_prompt)
    if not 0 <= result.index < len(candidates):
        print(f"pick_best: model returned out-of-range index {result.index} for {len(candidates)} candidates, using 0")
        return 0
    return result.index

# tournament-style comparison
async def get_next(candidates, base, prompt):
    assert base >= 2, "base must be at least 2, or the buckets never get smaller"
    assert candidates, "get_next needs at least one candidate"
    if len(candidates) <= base:
        return await pick_best(candidates, prompt)

    # buckets are the largest power of base below len(candidates), so every comparison is close to full:
    # 131 candidates -> buckets of 100 and 31 -> groups of 10. at most `base` buckets, since len <= bucket_size*base
    bucket_size = 1
    while bucket_size * base < len(candidates):
        bucket_size *= base
    starts = range(0, len(candidates), bucket_size)
    local_idxs = await asyncio.gather(*(get_next(candidates[s:s + bucket_size], base, prompt) for s in starts))
    targets = [s + local_idx for s, local_idx in zip(starts, local_idxs)]

    winner = await pick_best([candidates[t] for t in targets], prompt)
    return targets[winner]


### Analysis

# entity -> the facts that reference it directly (graph depth 1)
def entity_profiles(facts, entity_type):
    profiles = defaultdict(list)
    for fact in facts:
        for _, value in fact.fact:
            if type(value) is entity_type:
                profiles[value].append(fact)
    return profiles

# a text profile of an entity for the LLM: the entity, how many facts of each type mention it
# (so a missing regulation shows up as a 0), and each fact's summary with its evidence
def render_profile(entity, entity_facts, fact_types_of_interest):
    counts = {t.__name__: sum(type(f.fact) is t for f in entity_facts) for t in fact_types_of_interest}
    lines = [f"{type(entity).__name__}: {entity.model_dump_json()}",
             "fact counts: " + ", ".join(f"{name}={n}" for name, n in counts.items())]
    for f in entity_facts:
        lines.append(f"- [{type(f.fact).__name__}] {f.summary} (evidence: {f.evidence.artifact}, {f.evidence.year})")
    return "\n".join(lines)

# indices of the top k candidates, best first: repeatedly run the tournament and remove the winner
async def top_k_indices(candidates, k, prompt, base=10):
    remaining = list(range(len(candidates)))
    order = []
    for _ in range(min(k, len(candidates))):
        idx = await get_next([candidates[i] for i in remaining], base, prompt)
        order.append(remaining.pop(idx))
    return order

class Report(FrozenModel):
    report : str

# rank entities of one type by the criteria in prompt, then write a short report on each of the top k
async def analyze(facts, entity_type, fact_types_of_interest, criteria, top_k):
    profiles = entity_profiles(facts, entity_type)
    if not profiles:
        print(f"No {entity_type.__name__} entities found.")
        return []
    entities = list(profiles)
    rendered = [render_profile(e, profiles[e], fact_types_of_interest) for e in entities]
    ranking_prompt = f"""
    You are analyzing findings from the WHO report "State of the Science of Endocrine-Disrupting Chemicals 2026".
    Each candidate below is a {entity_type.__name__} with the facts the report states about it.
    Criteria: {criteria}
    Judge only from the facts given.
    """
    order = await top_k_indices(rendered, top_k, ranking_prompt)

    async def write_report(rank, i):
        prompt = f"""
        You are analyzing findings from the WHO report "State of the Science of Endocrine-Disrupting Chemicals 2026".
        This {entity_type.__name__} ranked #{rank} by these criteria: {criteria}
        {rendered[i]}

        Write a short report (3-5 sentences) on why it ranks highly by these criteria, citing the facts above.
        Judge only from the facts given.
        """
        return (await make_request(TypeAdapter(Report), "report", prompt)).report

    reports = await asyncio.gather(*(write_report(rank, i) for rank, i in enumerate(order, 1)))
    return [(entities[i], report) for i, report in zip(order, reports)]

def print_analysis(title, results):
    print(f"\n=== {title} ===")
    for rank, (entity, report) in enumerate(results, 1):
        name = getattr(entity, "name", None) or getattr(entity, "description", None) or entity.model_dump_json()
        print(f"\n{rank}. {name}\n{report}")

# return a short report of each chemical, in descending order of importance
# only doing graph depth 1
async def analyze_chemicals(facts, top_k = 5):
    return await analyze(facts, Chemical,
        [ChemicalFact, ChemicalDisruptionFact, ChemicalSourceFact, ChemicalRegulationFact],
        "the most harmful and least regulated chemical: severe and wide-ranging health effects, effects on "
        "vulnerable populations (children, pregnancy), many exposure sources, and little or no regulation.",
        top_k)

# short report of top k disruptions, in descending order of importance,
# most disrupted populations
async def analyze_disruptions(facts, top_k = 5):
    return await analyze(facts, Disruption,
        [ChemicalDisruptionFact, DisruptionDemographicFact],
        "the most important health disruption: the most severe effect, on the largest or most vulnerable "
        "populations, caused by the most chemicals.",
        top_k)

# what are the worst sources
async def analyze_exposures(facts, top_k = 5):
    return await analyze(facts, Source,
        [ChemicalSourceFact, DemographicExposureFact, SourceRegulationFact],
        "the worst exposure source: releases the most harmful chemicals, exposes the most people or the most "
        "vulnerable populations, and is the least regulated.",
        top_k)

# run every async stage in one event loop: the shared AsyncOpenAI client's pooled
# connections belong to the loop that opened them, so a second asyncio.run() breaks them
async def main():
    facts = await extract_facts()
    facts = [item for sublist in facts for item in sublist]
    print(f"{len(facts)} facts were extracted.")

    facts = await consolidate_facts(facts)
    print(f"{sum(len(f) for f in facts.values())} facts after consolidation.")
    all_facts = [f for fact_set in facts.values() for f in fact_set]

    chemicals, disruptions, exposures = await asyncio.gather(
        analyze_chemicals(all_facts), analyze_disruptions(all_facts), analyze_exposures(all_facts))
    print_analysis("Most harmful / least regulated chemicals", chemicals)
    print_analysis("Most important disruptions", disruptions)
    print_analysis("Worst exposure sources", exposures)
    return facts

facts = asyncio.run(main())
