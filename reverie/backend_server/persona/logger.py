import json
import os
from typing import Dict, Literal, Optional
from pydantic import BaseModel, Field
from pathlib import Path
from datetime import datetime

from persona.aid import Tool


class MessageLog(BaseModel):
    role: Literal["system", "user", "assistant"]
    content_txt: Optional[str] = None
    content_json: Optional[Dict] = None
    tools: Optional[list[Tool]] = None
    tool_calls: Optional[Optional[list[Dict]]] = None
    errors: Optional[list[str]] = None


class OperationLogger:

    def __init__(self, run_name: str):
        self.run_name = run_name
        self.op_index = 0
        self.step_index = 0

    def log(self, op_code: str, log_infos: list[MessageLog]):
        for i in range(len(log_infos)):
            self.log_message_info(op_code, i, log_infos[i])

        self.op_index += 1

    def log_message_info(self, op_code: str, step_index: int, log_info: MessageLog):
        common_path = f'service_logs/{self.run_name}/{str(self.op_index)}_{op_code}/'
        
        output_file = Path(common_path)
        output_file.mkdir(exist_ok=True, parents=True)

        content_txt_path = f'{common_path}{step_index}_{log_info.role}.txt'
        content_json_path = f'{common_path}{step_index}_{log_info.role}.json'
        tools_path = f'{common_path}{step_index}_tools.json'
        tool_calls_path = f'{common_path}{step_index}_calls.json'
        errors_path = f'{common_path}{step_index}_errors.json'
        
        if log_info.content_txt is not None:
            self.log_text(log_info.content_txt, content_txt_path)
        if log_info.content_json is not None:
            self.log_json(log_info.content_json, content_json_path)
        if log_info.tools is not None:
            self.log_json([t.dict() for t in log_info.tools], tools_path)
        if log_info.tool_calls is not None:
            self.log_json(log_info.tool_calls, tool_calls_path)
        if log_info.errors is not None:
            self.log_json(log_info.errors, errors_path)

        self.step_index += 1

    def log_json(self, obj, path: str):
        with open(path, 'w', encoding="utf-8") as f:
            json.dump(obj, f, indent=4)

    def log_text(self, content_txt: str, path: str):
        with open(path, 'w', encoding="utf-8") as f:
            f.write(content_txt)


class RuntimeErrorLogger:
    # General server runtime errors, separate from the logs of agent operations (grounding, planning, ...)

    def __init__(self, run_name: str):
        self.run_name = run_name

    def log(self, source: str, message: str):
        folder = Path(f'service_logs/{self.run_name}')
        folder.mkdir(exist_ok=True, parents=True)

        with open(folder / 'runtime_errors.log', 'a', encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} [{source}] {message}\n")


global current_run_logger
current_run_logger = OperationLogger(os.getenv("AGENT_LOG_FILE", "default"))

global runtime_error_logger
runtime_error_logger = RuntimeErrorLogger(os.getenv("AGENT_LOG_FILE", "default"))
