from typing import Dict, Optional
from pydantic import BaseModel, Field
from generation.operations.embed_operations import gen_embedding
from generation.requests import EmbeddingArray
from persona.aid import Entity, Tool
import regex as re
from persona.aid import CoreNode
from standard import ENTITY_FENCES


Embedding = tuple[float]

class InconsistentMemoryNode(Exception):
    # Raised when the entity ids mentioned in a node's description don't match the keys of its entity_snapshots
    def __init__(self, description: str, missing_snapshots: set[str], unmentioned_snapshots: set[str]):
        self.description = description
        self.missing_snapshots = missing_snapshots
        self.unmentioned_snapshots = unmentioned_snapshots
        super().__init__(
            f"Memory node entities do not match its description. "
            f"Mentioned without snapshot: {sorted(missing_snapshots)}. "
            f"Snapshot without mention: {sorted(unmentioned_snapshots)}. "
            f"Description: {description!r}"
        )


class MemoryNode():
    core: CoreNode
    embedding: EmbeddingArray
    creation_time: float
    touched_time: float

    def __init__(self, core: CoreNode, time: float):
        self.core = core
        self.creation_time = time
        self.touched_time = time
        self.embedding = gen_embedding(core.description)
        self.checkConsistency()

    def checkConsistency(self):
        mentioned = extract_ids(self.core.description)
        referenced = set(self.core.entity_snapshots.keys())

        if mentioned != referenced:
            raise InconsistentMemoryNode(self.core.description, mentioned - referenced, referenced - mentioned)

    def touch(self, curr_time: float):
        self.touched_time = curr_time
    

MemorySection = Dict[str, MemoryNode]
MemoryBatch = Dict[str, MemorySection]


def extract_ids(description: str) -> set[str]:
    # Returns ids exactly as written in the description, fences included (e.g. ID_00006_ID)
    pattern = (
        rf"{re.escape(ENTITY_FENCES[0])}"
        r"[a-zA-Z0-9_-]+"
        rf"{re.escape(ENTITY_FENCES[1])}"
    )
    mentioned: set[str] = set(re.findall(pattern, description))

    return mentioned
