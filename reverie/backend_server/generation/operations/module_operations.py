from pydantic import BaseModel, Field

from persona.aid import AgentRoutine, ChatMessage, FeedbackProcessingSchema, GroundingSequence, Schema, ThoughtAndSuggestionSchema, Tool, ToolCall, ToolSimplified
from generation.prompt_building.prompt_building import *
from generation.requests import llm_request
from persona.aid import CoreNode
from persona.aid import ChatMessage
from persona.logger import MessageLog, OperationLogger
from standard import FOCAL_POINT_SCHEMA, FOCAL_POINT_AUX_SCHEMAS, ROUTINE_SELECTION_SCHEMA, STANDARD_INSTRUCTIONS, STANDARD_ROUTINE_SELECTION_INSTRUCTIONS, FocalPointsSchema, GroundSchema, PlanSchema, ThoughtSchema, RoutineSelectionSchema
from persona.agent import Agent
from typing import Dict, Optional, Any

import json

from persona.logger import current_run_logger


done = False

def gen_plan(
    agent: Agent,
    relevant_state: Dict,
    context: list[str],
    entities: dict[str, tuple[bool, str]]
):
    message_logs: list[MessageLog] = []
    log_code: str = "plan"
    
    system_prompt, user_prompt = create_standard_prompt(
        state = relevant_state,
        memory = context,
        entities = entities,
        goal = agent.plan.goal,
        tools = [Tool.create(t) for t in agent.blackboard.generic_tools.values()],
        instructions = agent.settings.planning.instructions,
        schema = PlanSchema.schema_json(indent=4),
        task = "Examine the available tools and your entity knowledge to formulate a plan aligned with your current goal"
    )
    content, tool_calls = llm_request(
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt)
        ],
        tools = [Tool.create(t) for t in agent.blackboard.generic_tools.values()],
        tool_choice = "none",
        log_name = "plan",
        content_format = "json"
    )

    message_logs += [
        MessageLog(
            role="system",
            content_txt=system_prompt
        ),
        MessageLog(
            role="user",
            content_txt=user_prompt
        )
    ]

    if content is not None:
        clean_content = clean_up_plan(content)
        
        message_logs.append(MessageLog(
            role="assistant",
            content_json=clean_content.dict()
        ))
        current_run_logger.log(log_code, message_logs)
        
        return clean_content
    else:
        message_logs.append(MessageLog(
            role="assistant",
            errors=["Content was null while generating plan"]
        ))
        current_run_logger.log(log_code, message_logs)

        raise Exception("Content was null while generating plan")


def gen_grounding(
    agent: Agent,
    relevant_state: Dict,
    context: list[str],
    entities: dict[str, tuple[bool, str]],
    plan_task: Dict[str, Any],
    failed_action: Optional[ToolCall] = None
    #actions_taken: list[ToolCall]
):
    # system_prompt = create_instructions_sec([
    #     "Respond with a single JSON object",
    #     "Your json response must conform to the schema specified in #Response Schema Definition"
    #     "The only possible actions are suggested by the tags contained in each entity listed in #Entity Instances"
    #     "Only produce actions which are suggested by these tags, otherwise default to the action 'Complete this task'"
    # ])

    message_logs: list[MessageLog] = []
    log_code: str = "ground"

    system_prompt = create_instructions_sec([
        "Current Thought is your previous interpretation of the situation and might not have been acted on. Sequence of Performed Actions lists the actions that were actually executed, marked ✓ if they succeeded or FAILED if they did not take effect. Use it together with the world state described by State and Entity Instances to determine what progress has been made towards your goal",
        "Tools marked [NOT AVAILABLE] are known actions that cannot currently be executed. They may be considered for future actions, but must never be selected as the next immediate action"
    ]) + create_mainschema_sec(json.dumps(ThoughtAndSuggestionSchema.schema(), indent=4))

    user_prompt = \
        create_state_sec(relevant_state) \
        + create_memory_sec(context) \
        + create_entities_sec(entities) \
        + create_performed_actions_sec(agent.blackboard.performed_actions, agent.blackboard.performed_actions_truncated) \
        + create_current_thought_sec(agent.recall.current_thought) \
        + create_userprompt_tools(agent.blackboard.generic_tools) \
        + create_goal_sec(agent.plan.goal) \
        + create_task_sec("Answer according to the provided response schema")#"Continue the thought sequence in Recent Thoughts by adding a thought derived from your goals, memories, previous thoughts and the current state of the world. Also finish with a suggestion to what the next immediate action should be, for example in the format: 'Next call: <chosen action>'.")
        #+ create_mainschema_sec(CustomSchemaA.schema_json(indent=4))
        #+ create_current_task_sec(plan_task) \

    # Failed actions are now shown as FAILED in the Sequence of Performed Actions, so no separate Errors section is added

    tools = [Tool.create(t) for t in agent.blackboard.generic_tools.values()]

    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_prompt)
    ]

    message_logs += [
        MessageLog(
            role="system",
            content_txt=system_prompt,
        ),
        MessageLog(
            role="user",
            content_txt=user_prompt,
        )
    ]
        
    content, tool_calls = llm_request(
        messages = messages,
        content_format = "text",
        tool_choice = "none"
    ) 

    if content is None:
        message_logs.append(MessageLog(
            role="assistant",
            errors=["No content was created"]
        ))
        current_run_logger.log(log_code, message_logs)
        raise Exception("Content is null at generation of fist phase of grounding") 

    reasoning = clean_up_thought_before_action(content)

    user_prompt = "Now produce tool calls that attempt to execute the action you indicated"

    reasoning_message = ChatMessage(role = "assistant")
    if content is not None:
        reasoning_message.content = content
    if tool_calls is not None:
        reasoning_message.tool_calls = tool_calls

    messages += [
        reasoning_message,
        ChatMessage(role="user", content=user_prompt)
    ]

    message_logs += [
        MessageLog(
            role="assistant",
            content_json=reasoning.dict(),
            tools=tools
        ),
        MessageLog(
            role="user",
            content_txt=user_prompt,
        )
    ]

    tools = [
        Tool.create(t) \
        for t in agent.blackboard.generic_tools.values()
        if t.enabled
        if False not in [
            a.enum is not None and len(a.enum) > 0
            for a in t.arguments.values()
        ]
    ]

    valid = False
    errors: list[str] = []
    final = None
    while not valid:
        content, tool_calls = llm_request(
            messages = messages,
            tools = tools,
            tool_choice = "required",
            content_format = "text",
            log_name = "ground_phase_2",
        )

        new_message = ChatMessage(role="assistant")
        new_message_log = MessageLog(
            role="assistant",
            tools=tools
        )

        if content is not None:
            new_message.content = content
            new_message_log.content_txt = content
        if tool_calls is not None:
            new_message.tool_calls = tool_calls
            new_message_log.tool_calls = tool_calls
        else:
            new_message_log.errors = ["No tool calls were created", "error"]
            message_logs.append(new_message_log)
            current_run_logger.log("ground", message_logs)
            raise Exception("Tool_calls is null at generation of second phase of grounding")

        messages.append(new_message)
        message_logs.append(new_message_log)

        try:
            final = [ToolCall(name=d["function"]["name"], arguments=json.loads(d["function"]["arguments"])) for d in tool_calls]
            valid, errors = validate_ground(final, [t for t in agent.blackboard.generic_tools.values() if t.enabled])
        except json.JSONDecodeError as ex:
            errors = [f"Your response either didn't respect the schema or was ill-formated"]

        if not valid:
            prompt = \
                "Your response includes the following errors:\n" + "\n".join([f"\t- {err}" for err in errors]) + "\n\n" + \
                "Provide a new tool call corrects those errors"
            messages.append(ChatMessage(
                role="user",
                content=prompt
            ))
            message_logs.append(MessageLog(
                role="user",
                content_txt=prompt,
            ))

    current_run_logger.log(log_code, message_logs)

    return reasoning, final


def gen_routine_selection(
    routines: list[AgentRoutine],
    relevant_state: Dict,
    context: list[str],
):
    message_logs: list[MessageLog] = []
    log_code: str = "routine_goal"
    
    system_prompt, user_prompt = create_standard_prompt(
        state = relevant_state,
        memory = context,
        routines = routines,
        instructions = STANDARD_INSTRUCTIONS + STANDARD_ROUTINE_SELECTION_INSTRUCTIONS,
        schema = RoutineSelectionSchema.schema_json(indent=4),
        task = "Select a routine and generate a fitting goal"
    )
    content, tool_calls = llm_request(
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt)
        ],
        log_name = "routine_goal",
        content_format = "json"
    )

    message_logs += [
        MessageLog(
            role="system",
            content_txt=system_prompt
        ),
        MessageLog(
            role="user",
            content_txt=user_prompt
        )
    ]

    if content is not None:
        clean_content = clean_up_routine_selection(content)
        
        message_logs.append(MessageLog(
            role="assistant",
            content_json=clean_content.dict()
        ))
        current_run_logger.log(log_code, message_logs)
        
        return clean_content
    else:
        message_logs.append(MessageLog(
            role="assistant",
            errors=["Content was null while generating routine selection and goal"]
        ))
        current_run_logger.log(log_code, message_logs)
        
        raise Exception("Content was null while generating routine selection and goal")


def gen_focal_points(
    agent: Agent,
    relevant_state: Dict,
    context: list[str],
    length: int = 3
):
    message_logs: list[MessageLog] = []
    log_code: str = "focal_points"
    
    system_prompt, user_prompt = create_standard_prompt(
        state = relevant_state,
        memory = context,
        goal = agent.plan.goal,
        schema = FocalPointsSchema.schema_json(indent=4),
        task = f"Respond with a list of {length} focal points that would be useful for retrieval of memories for this agent."
    )
    content, tool_calls = llm_request(
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt)
        ],
        log_name = "focal_points",
        content_format = "json"
    )

    message_logs += [
        MessageLog(
            role="system",
            content_txt=system_prompt
        ),
        MessageLog(
            role="user",
            content_txt=user_prompt
        )
    ]

    if content is not None:
        clean_content = clean_up_focal_points(content)
                
        message_logs.append(MessageLog(
            role="assistant",
            content_json=clean_content.dict()
        ))
        current_run_logger.log(log_code, message_logs)
        
        return clean_content
    else:
        message_logs.append(MessageLog(
            role="assistant",
            errors=["Content was null while generating focal_points"]
        ))
        current_run_logger.log(log_code, message_logs)

        raise Exception("Content was null while generating focal_points")


def gen_node_poignancy(
    agent: Agent,
    context: list[str],
    entities: dict[str, tuple[bool, str]],
    description: str
) -> FeedbackProcessingSchema:
    message_logs: list[MessageLog] = []
    log_code: str = "poignancy"
    
    system_prompt = create_instructions_sec([
        "Your response will be a JSON object",
        "Your response object will follow the schema defined in Response Schema Definition"
    ]) + create_mainschema_sec(json.dumps(json.loads(FeedbackProcessingSchema.schema_json()), indent=4))

    user_prompt = create_goal_sec(agent.plan.goal) \
        + create_memory_sec(context) \
        + create_entities_sec(entities) \
        + create_observations_sec(agent.observation_description) \
        + create_event_sec(description)

    content, tool_calls = llm_request(
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt)
        ],
        log_name = "poignancy",
        content_format = "json"
    )

    message_logs += [
        MessageLog(
            role="system",
            content_txt=system_prompt
        ),
        MessageLog(
            role="user",
            content_txt=user_prompt
        )
    ]

    if content is not None:
        clean_content = clean_up_node_poignancy(content)
                        
        message_logs.append(MessageLog(
            role="assistant",
            content_json=clean_content.dict()
        ))
        current_run_logger.log(log_code, message_logs)

        return clean_content
    else:
        message_logs.append(MessageLog(
            role="assistant",
            errors=["Content was null while generating node poignancy"]
        ))
        current_run_logger.log(log_code, message_logs)

        raise Exception("Content was null while generating node poignancy")


def gen_thought(
    agent: Agent,
    relevant_state: Dict,
    context: list[str],
    entities: dict[str, tuple[bool, str]]
):
    message_logs: list[MessageLog] = []
    log_code: str = "poignancy"
    
    system_prompt = create_instructions_sec([
        "Your response will be a JSON object",
        "Your response object will follow the schema defined in Response Schema Definition"
    ]) + create_mainschema_sec(json.dumps(json.loads(FeedbackProcessingSchema.schema_json()), indent=4))
    
    system_prompt, user_prompt = create_standard_prompt(
        state = relevant_state,
        goal = agent.plan.goal,
        memory = context,
        entities = entities,
        instructions = agent.settings.reflection.instructions,
        schema = ThoughtSchema.schema_json(indent=4),
        #aux_schemas = agent.settings.reflection.aux_schemas,
        task = "Make a thought."
    )

    content, tool_calls = llm_request(
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt)
        ],
        log_name = "thought",
        content_format = "json"
    )

    message_logs += [
        MessageLog(
            role="system",
            content_txt=system_prompt
        ),
        MessageLog(
            role="user",
            content_txt=user_prompt
        )
    ]

    if content is not None:
        clean_content = clean_up_thought(content)
                                
        message_logs.append(MessageLog(
            role="assistant",
            content_json=clean_content.dict()
        ))
        current_run_logger.log(log_code, message_logs)

        return clean_content
    else:
        message_logs.append(MessageLog(
            role="assistant",
            errors=["Content was null while generating thought"]
        ))
        current_run_logger.log(log_code, message_logs)

        raise Exception("Content was null while generating thought")


def clean_up_plan(response_string: str) -> PlanSchema:
    start = response_string.find('{')
    end = response_string.rfind('}') + 1
    clean_string = response_string[start:end]
    obj = PlanSchema.parse_obj(json.loads(clean_string))

    return obj


def clean_up_thought_before_action(response_string: str) -> ThoughtAndSuggestionSchema:
    start = response_string.find('{')
    end = response_string.rfind('}') + 1
    clean_string = response_string[start:end]
    obj = ThoughtAndSuggestionSchema.parse_obj(json.loads(clean_string))

    return obj


def clean_up_ground(response_string: str) -> GroundSchema:
    start = response_string.find('{')
    end = response_string.rfind('}') + 1
    clean_string = response_string[start:end]
    obj = json.loads(clean_string)

    return GroundSchema.parse_obj(obj)


def clean_up_focal_points(response_string: str) -> FocalPointsSchema:
    start = response_string.find('{')
    end = response_string.rfind('}') + 1
    clean_string = response_string[start:end]
    obj = json.loads(clean_string)

    return FocalPointsSchema.parse_obj(obj)


def clean_up_node_poignancy(response_string: str) -> FeedbackProcessingSchema:
    start = response_string.find('{')
    end = response_string.rfind('}') + 1
    clean_string = response_string[start:end]
    obj = json.loads(clean_string)

    return FeedbackProcessingSchema.parse_obj(obj)


def clean_up_routine_selection(response_string) -> RoutineSelectionSchema:
    start = response_string.find('{')
    end = response_string.rfind('}') + 1
    clean_string = response_string[start:end]
    obj = json.loads(clean_string)

    return RoutineSelectionSchema.parse_obj(obj)


def clean_up_thought(response_string: str) -> ThoughtSchema:
    start = response_string.find('{')
    end = response_string.rfind('}') + 1
    clean_string = response_string[start:end]
    obj = json.loads(clean_string)

    return ThoughtSchema.parse_obj(obj)


def validate_ground(final: list[ToolCall], tools: list[ToolSimplified]) -> tuple[bool, list[str]]:
    result = True
    errors = []

    for call in final:
        tool_match = next((t for t in tools if t.name == call.name), None)
        if tool_match is None:
            result = False
            errors.append(f"You called '{call.name}', this tool was not presented to you at the time")
        else:
            for key, arg in call.arguments.items():
                arg_match = tool_match.arguments.get(key)
                if arg_match is None:
                    result = False
                    errors.append(f"Your call for '{call.name}' contains an argument '{key}', this argument does not exist")
                elif arg_match.enum is not None and arg not in arg_match.enum:
                    result = False
                    errors.append(f"In the call for '{call.name}', the value '{arg}' for the argument '{key}' is not valid, the value should be contained in this set: {set(arg_match.enum)}")

    return result, errors


def create_standard_prompt(
    task: Optional[str] = None,
    instructions: Optional[list[str]] = None,
    schema: Optional[str] = None,
    routines: Optional[list[AgentRoutine]] = None,
    goal: Optional[str] = None,
    state: Optional[Dict] = None,
    memory: Optional[list[str]] = None,
    entities: Optional[dict[str, tuple[bool, str]]] = None,
    affordances: Optional[list[Dict]] = None,
    plan_task: Optional[Dict] = None,
    actions_taken: Optional[list[ToolCall]] = None,
    tools: Optional[list[Tool]] = None
):
    system_prompt = ""
    user_prompt = ""

    ### System prompt

    if instructions is not None and len(instructions) > 0:
        system_prompt += create_instructions_sec(instructions)
    if schema is not None:
        system_prompt += create_mainschema_sec(schema)

    ### User prompt
    if routines is not None:
        user_prompt += create_routines_sec(routines)
    if goal is not None:
        user_prompt += create_goal_sec(goal)
    if state is not None:
        user_prompt += create_state_sec(state)
    if memory is not None:
        user_prompt += create_memory_sec(memory)
    if entities is not None:
        user_prompt += create_entities_sec(entities)
    if affordances is not None:
        user_prompt += create_affordances_sec(affordances)

    #user_prompt += create_task_sec(task, plan_task, actions_taken)

    return system_prompt, user_prompt
