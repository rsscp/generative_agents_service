import time

from persona.agent import Agent, AgentSetup


def get_op_foundations(agent: Agent):
    core = agent.recall.core
    cache = agent.recall.cache

    context: list[str] = []
    known_entity_keys = set([
        value
        for tool in agent.blackboard.generic_tools.values()
        for property in tool.arguments.values()
        if property.enum is not None
        for value in property.enum
    ]).union([
        mention
        for entity in agent.blackboard.attended_entities.values()
        for mention in entity.relations.keys()
    ]).difference(agent.blackboard.attended_entities.keys())

    for node in core:
        context.append(node.core.description)
        known_entity_keys.union(node.core.entity_snapshots.keys())

    for sec in cache.sections.values():
        for node in sec.values():
            context.append(node.core.description)
            known_entity_keys.union(node.core.entity_snapshots.keys())

    state: dict[str, str] = {key: agent.blackboard.state[key] for key in agent.settings.planning.contract.state_keys}

    entities: dict[str, tuple[bool, str]] = {
        key: (False, agent.recall.entity_snapshots[key].format_entity_description())
        for key in known_entity_keys
    } | {
        key: (True, entity.format_entity_description())
        for key, entity in agent.blackboard.attended_entities.items()
    }
                        
    return state, context, entities


def get_op_foundations_setup(agent: AgentSetup):
    if agent.recall is None:
        raise Exception("Setup memory before requesting routine selection")
    if agent.plan_settings is None:
        raise Exception("Setup planning before requesting routine selection")

    core = agent.recall.core
    state = {key: agent.blackboard.state[key] for key in agent.plan_settings.contract.state_keys}
    context = {
        "core": [
            {
                "memory": node.core.description,
                "entity_snapshots": node.core.entity_snapshots
            }
            for node in core
        ]
    }

    return state, context

def get_op_foundations_s(agent: AgentSetup):
    if agent.recall is None:
        raise Exception("Setup memory before requesting routine selection")
    if agent.plan_settings is None:
        raise Exception("Setup planning before requesting routine selection")

    context: list[str] = []
    known_entity_keys = set([
        value
        for tool in agent.blackboard.generic_tools.values()
        for property in tool.arguments.values()
        if property.enum is not None
        for value in property.enum
    ]).union([
        mention
        for entity in agent.blackboard.attended_entities.values()
        for mention in entity.relations.keys()
    ]).difference(agent.blackboard.attended_entities.keys())

    for node in agent.recall.core:
        context.append(node.core.description)
        known_entity_keys.union(node.core.entity_snapshots.keys())

    state = {key: agent.blackboard.state[key] for key in agent.plan_settings.contract.state_keys}

    entities: dict[str, tuple[bool, str]] = {
        key: (False, agent.recall.entity_snapshots[key].format_entity_description())
        for key in known_entity_keys
    } | {
        key: (True, entity.format_entity_description())
        for key, entity in agent.blackboard.attended_entities.items()
    }
                        
    return state, context, entities