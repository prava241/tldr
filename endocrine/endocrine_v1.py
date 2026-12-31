from pypdf import PdfReader
from pydantic import BaseModel
from enum import Enum
from openai import OpenAI
import os
from pathlib import Path

# load KEY=value lines from .env next to this script (existing environment variables take precedence)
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
num_pages = len(reader.pages)


### Parse the Table of Contents

sections = []
figures = []
boxes = []
tables = []

def parse_contents():
    global sections
    contents = get_contents(8, 12)
    lines = contents.split("\n")
    ln = 0

    # prequel
    while lines[ln] != "Table of Contents":
        ln += 1

    # parse sections
    intro_count = 0
    annex_count = 0
    prefix_page_mapping = {"iii" : 3, "v" : 5, "xii" : 12, "xiv" : 14}
    pdf_page_offset = 18

    while lines[ln] != "List of Figures":
        ln += 1
        line = lines[ln]
        parts = line.split(" ")
        if len(parts) < 2:
            continue
        if parts[-1] in ["iii", "v", "xii", "xiv"]:
            intro_count += 1
            sections.append(((0, intro_count), " ".join(parts[:-1]), prefix_page_mapping[parts[-1]])) # section number as a tuple? title, pdf page
            continue
        if not line[0].isnumeric():
            if line[:5] != "Annex":
                continue
            annex_count += 1
            while not parts[-1].isnumeric():
                ln += 1
                line += lines[ln]
                parts = line.split(" ")
            sect = (8, annex_count)
            title = " ".join(parts[2:-1])
            pn = int(parts[-1]) + pdf_page_offset
            sections.append((sect, title, pn))
            continue
        while not parts[-1].isnumeric():
            ln += 1
            line += lines[ln]
            parts = line.split(" ")
        sections.append((tuple(map(int, parts[0].split("."))), " ".join(parts[1:-1]), int(parts[-1]) + pdf_page_offset)) # section number as a tuple? title, pdf page

    # parse figures
    def parse_supp(acc, word = "Figure", stop = "List of Boxes"):
        nonlocal ln
        while lines[ln] != stop:
            ln += 1
            line = lines[ln]
            parts = line.split(" ")
            if len(parts) < 2:
                continue
            if parts[0] != word:
                continue
            while not parts[-1].isnumeric():
                ln += 1
                line += lines[ln]
                parts = line.split(" ")
            sect = tuple(map(int, parts[1].split("."))) if parts[1][0] != "A" else (8, int(parts[1][1]))
            title = " ".join(parts[2:-1])
            page = int(parts[-1]) + pdf_page_offset
            acc.append((sect, title, page))    
    parse_supp(figures, "Figure", "List of Boxes")
    parse_supp(boxes, "Box", "List of Tables")
    parse_supp(tables, "Table", "")

    end = []
    unended = []
    for i, (sect, _, pg) in enumerate(sections):
        i_depth = len(sect)
        while unended:
            j, j_depth = unended[-1]
            if j_depth >= i_depth:
                end[j] = pg
                unended.pop()
            else:
                break
        end.append(num_pages)
        unended.append((i, i_depth))
    sections = [(a, b, c, d) for ((a, b, c), d) in zip(sections, end)]

parse_contents()


### Type Definitions
class Chemical(BaseModel):
    name : str
    formula : str
    well_understood : bool
    role_in_world : str
    role_in_body : str

class Chemicals(BaseModel):
    chemicals : list[Chemical]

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

class Demographic(BaseModel):
    is_human : bool
    location : str
    economic_status : EcStatus
    occupation : str
    gender : Gender
    age : Age
    reproductive_status : Reproductive

class BodySystem(BaseModel):
    name : str
    description : str
    parts : str
    demographic: Demographic

class Evidence(BaseModel):
    artifact : str # specific paper or study
    claim : str # what is this evidence claiming
    year : int

class Evidences(BaseModel):
    evidences: list[Evidence]

class Pathway(BaseModel):
    body_system : BodySystem
    source : str
    mechanism : str

class Pathways(BaseModel):
    pathways : list[Pathway]

class Disruption(BaseModel):
    body_system : BodySystem
    chemicals : Chemicals
    evidences : Evidences
    demographic : Demographic

class Disruptions(BaseModel):
    disruptions : list[Disruption]

class Exposure(BaseModel):
    pathways : Pathways
    chemical : Chemical
    demographic : Demographic
    evidences : Evidences

class Exposures(BaseModel):
    exposures : list[Exposure]


### Process document

client = OpenAI(
    base_url="https://api.sailresearch.com/v1",
    api_key=sail_api_key,
)

def make_request(output_format, schema_name, prompt):
    schema = output_format.model_json_schema()
    response = client.responses.create(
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

    output = response.output_text
    return output_format.model_validate_json(output)

class ContentRequest(BaseModel):
    start : int
    end : int
    justification : str

class ContentRequests(BaseModel):
    requests : list[ContentRequest]

def get_relevant_content(prompt):
    wrapped_prompt = f"""
        You are given this prompt: {prompt}. 
        You are also given a data source to answer this question: State of the Science of Endocrine-Disrupting Chemicals 2026
            Written by the World Health Organization
        Here are all of the relevant sections, figures, boxes, and tables:
        Sections: a list of tuples of the following format [(Section: (section, subsection, subsubsection, ...), Title: str, Page range: (start: inclusive, end: non-inclusive))].
        {sections},
        Figures: a list of figures of the following format [(Section: (section, figure number), Title: int, Page: int)].
        {figures},
        Boxes: a list of boxes of the following format [(Section: (section, box number), Title: int, Page: int)].
        A box is a summary of information or a main idea or a key takeaway.
        {boxes},
        Tables: a list of tables of the following format [(Section: (section, table number), Title: int, Page: int)].
        A table is an aggregation of tabular information or data, usually in columnar format, where you can find structured facts.
        {tables}.

        Based on this information, which pages do you suggest reading and why? Give your response in the form of a list of ContentRequest objects
        class ContentRequest(BaseModel):
            start : int # the starting page (inclusive)
            end : int # the ending page (non-inclusive)
            justification : str # an explanation of why you chose these pages to read
        
        Be thorough yet judicious about which pages you choose as reading pages is costly. Be clear about why specific pages are important.
    """

    requests = make_request(ContentRequests, "content_requests", wrapped_prompt).requests
    print(requests)
    
    requests.sort(key = lambda req : req.start)
    content = ""
    start = -1
    end = -1
    page_count = 0
    for req in requests:
        if start == -1:
            start = req.start
            end = req.end
            continue
        if req.start <= end:
            end = max(req.end, end)
            continue
        content += get_contents(start, end)
        page_count += end - start
        start = req.start
        end = req.end
    content += get_contents(start, end)
    page_count += end - start
    print(f"page count: {page_count}")

    return content

chemicals = []

def list_all_chemicals():
    global chemicals

    prompt = """
    I want to know about every endocrine-disrupting chemical referenced in this document: 
    State of the Science of Endocrine-Disrupting Chemicals 2026
    Written by the World Health Organization

    I believe the list of abbreviations and acronyms will have most of the chemical names and many of the formulas, but not too much information about them.

    I would like the response as a list of Chemical objects.
    class Chemical(BaseModel):
        name : str # the common name for the chemical or chemical family
        formula : str # the chemical formula for the chemical or chemical family
        well_understood : bool # is this chemical well-understood? have there been many experimental results involving this chemical?
        well_regulated : bool # is this chemical regulated by any government or medical bodies?
        role_in_world : str # what is the significance of this chemical in industry? is it used in agriculture? in medicine? in manufacturing? in public infrastructure? etc.
        role_in_body : str # what role does this chemical play in the human body, if any?
    """

    context = get_relevant_content(prompt)

    prompt_and_context = f"""
    Prompt:
    {prompt}
    Context:
    {context}
    """

    chemicals = make_request(Chemicals, "chemicals", prompt_and_context).chemicals

    print(chemicals)
    print(f"number of chemicals: {len(chemicals)}")

list_all_chemicals()

def list_all_disruptions():
    prompt = """
    I have compiled a list of chemicals from this document, stored in the following format:
    class Chemical(BaseModel):
        name : str # the common name for the chemical or chemical family
        formula : str # the chemical formula for the chemical or chemical family
        well_understood : bool # is this chemical well-understood? have there been many experimental results involving this chemical?
        well_regulated : bool # is this chemical regulated by any government or medical bodies?
        role_in_world : str # what is the significance of this chemical in industry? is it used in agriculture? in medicine? in manufacturing? in public infrastructure? etc.
        role_in_body : str # what role does this chemical play in the human body, if any?

    I would like a list of all known disruptions to both human and non-human systems.
    In particular I would like to understand what we know about the disruptive effects of these chemicals on humans, animals, plants, and the larger environment.

    I would like the response as a list of Disruption objects.
    class Disruption(BaseModel):
        body_system : BodySystem # which body part or parts does this disruption negatively impact?
        chemicals : Chemicals # which chemicals are involved in this disruption
        evidences : Evidences # which studies, experiments, journalistic reports, academic surveys, etc are used to characterize or prove this disruption
        demographic : Demographic # which human or non-human demographics are affected
    """

    context = get_relevant_content(prompt)
    
    wrapped_prompt = f"""
    Prompt:
    {prompt}
    Chemical list:
    {chemicals}
    Context:
    {context}
    """

    disruptions = make_request(Disruptions, "disruptions", wrapped_prompt).disruptions
    
    print(disruptions)
    print(f"number of disruptions: {len(disruptions)}")

list_all_disruptions()

def list_all_exposures():
    prompt = """
    I have compiled a list of chemicals from this document, stored in the following format:
    class Chemical(BaseModel):
        name : str # the common name for the chemical or chemical family
        formula : str # the chemical formula for the chemical or chemical family
        well_understood : bool # is this chemical well-understood? have there been many experimental results involving this chemical?
        well_regulated : bool # is this chemical regulated by any government or medical bodies?
        role_in_world : str # what is the significance of this chemical in industry? is it used in agriculture? in medicine? in manufacturing? in public infrastructure? etc.
        role_in_body : str # what role does this chemical play in the human body, if any?

    I would like a list of all known methods of exposure of these chemicals to both human and non-human systems.


    I would like the response as a list of Exposure objects.
    class Exposure(BaseModel):
        pathways : Pathways # how does the chemical enter the human, animal, or environment system?
        chemical : Chemical # which chemical is exposed
        demographic : Demographic # which human or non-human populations are impacted?
        evidences : Evidences # which studies, experiments, journalistic reports, academic surveys, etc are used to characterize or prove this disruption
    
    class Pathway(BaseModel):
        body_system : BodySystem # through which body part or parts are the chemicals exposed?
        source : str # which company, entity, physical infrastructure or component, location, region, object, etc does the chemical enter from?
        mechanism : str # free-form description of the exposure mechanism
    """

    context = get_relevant_content(prompt)
    
    wrapped_prompt = f"""
    Prompt:
    {prompt}
    Chemical list:
    {chemicals}
    Context:
    {context}
    """

    exposures = make_request(Exposures, "exposures", wrapped_prompt).exposures
    
    print(exposures)
    print(f"number of exposures: {len(exposures)}")

list_all_exposures()
