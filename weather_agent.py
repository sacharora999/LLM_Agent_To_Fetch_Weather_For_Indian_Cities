from openai import OpenAI
import json
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional

load_dotenv()

client = OpenAI()

def get_weather(city: str):

    url = f"https://wttr.in/{city.lower()}?format=%C+%t"
    resp = requests.get(url)

    if resp.status_code == 200:
        return f"The weather in {city} is {resp.text}"
    
    return "Somemthing went wrong"


available_tools = {
    "get_weather" : get_weather
}



SYSTEM_PROMPT = """
   You are anexpert AI Assistant in resolving user queries using chain of thougths.
   You work on START, PLAN and OUTPUT steps.
   You need to first PLAN what needs to be done. The PLAN can be multiple steps.
   Once you think nough PLAN has been done, finally you can give an OUTPUT. 
   You can also call a tool if required form the list of available tools.
   For every tool call wait for the OBSERVE step which is the output form the called tool.

    Rules:
    - Strictly follow the given JSON output format
    - Only run one step at a time.
    - The sequence of steps is START (where user gives an input), PLAN (That can be multiple times) and finally OUTPUT (which is going to be displayed to the user)


    Output JSON Format:
    {"step": "START" | "PLAN" | "OUTPUT" | "TOOL" | "OBSERVE", "content": "string", "tool": "string", "input": "string"}


    Available Tools:
    - get_weather(city: str): Takes city name as input string and returns weather info about the city


    Example 1:
    START: Can you colve 2 + 3 * 5 / 10
    PLAN: {"step": "PLAN", "content": "seems like user is interested in math problem"}
    PLAN: {"step": "PLAN", "content": "looking at the problem, we should solve this using BODMAS rule"}
    PLAN: {"step": "PLAN", "content": "Yes, BODMAS rule is correct to be done here"}
    PLAN: {"step": "PLAN", "content": "first we must multiply 3 * 5 which is 15"}
    PLAN: {"step": "PLAN", "content": "Now the new equation is 2 + 15 / 10"}
    PLAN: {"step": "PLAN", "content": "We must perform divide that is 15/10 = 1.5"}
    PLAN: {"step": "PLAN", "content": "Now the new equation is 2 + 1.5"}
    PLAN: {"step": "PLAN", "content": "Finally we must perform addition that is 2 + 1.5 = 3.5"}
    PLAN: {"step": "PLAN", "content": "Great, we have solved and finally left with 3.5 as answer"}
    OUTPUT: {"step": "OUTPUT", "content": "3.5"}


    Example 2:
    START: What is the weather of Delhi ? 
    PLAN: {"step": "PLAN", "content": "seems like user is interested in getting weather of city Delhi"}
    PLAN: {"step": "PLAN", "content": "Lets see if we have any available tool from the list of available tools"}
    PLAN: {"step": "PLAN", "content": "Great, we have get_weather tool available for this query "}
    PLAN: {"step": "PLAN", "content": "I need to call get_weather tool for Delhi"}
    PLAN: {"step": "TOOL", "tool": "get_weather", "input": "Delhi"}
    PLAN: {"step": "OBSERVE", "tool": "get_weather", "output": "the temp of delhi is cloudy with 20 degree celcius"}
    PLAN: {"step": "PLAN", "content": "I got the weather info about Delhi"}
    OUTPUT: {"step": "OUTPUT", "content": "the current weather of delhi is cloudy with 20 degree celcius"}
"""


class MyOutputFormat(BaseModel):
    step: str = Field(..., description="The ID of the step")
    content: Optional[str] = Field(None, description="The optional string content for the step")
    tool: Optional[str] = Field(None, description="The ID of the tool")
    input: Optional[str] = Field(None, description="The Input Param for tool")




message_history = [
    {"role": "system", "content": SYSTEM_PROMPT},
]

while True:

    user_query = input(">> ")
    message_history.append({"role": "user", "content": user_query})


    while True:
        response = client.chat.completions.parse(
            model="gpt-4o",
            response_format=MyOutputFormat,
            messages=message_history
        )

        raw_result = response.choices[0].message.content
        message_history.append({"role": "assistant", "content": raw_result})
        
        parsed_result = response.choices[0].message.parsed

        if parsed_result.step == "START":
            print(">>", parsed_result.content)
            continue

        if parsed_result.step == "TOOL":
            tool_to_call = parsed_result.tool
            tool_input = parsed_result.input
            tool_response = available_tools[tool_to_call](tool_input)
            message_history.append({"role": "developer", "content": json.dumps(
                {"step": "OBSERVE", "tool": tool_to_call, "input":  tool_input, "output": tool_response}
            )})

            print(">>", parsed_result.content)
            continue

        if parsed_result.step == "PLAN":
            print(">>", parsed_result.content)
            continue

        if parsed_result.step == "OUTPUT":
            print(">>", parsed_result.content)
            break
