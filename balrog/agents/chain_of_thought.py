import copy
import re

from balrog.agents.base import BaseAgent
from balrog.client import LLMClientWrapper

import numpy as np

class ChainOfThoughtAgent(BaseAgent):
    """An agent that performs actions using a chain-of-thought reasoning process."""

    def __init__(self, client_factory: LLMClientWrapper, prompt_builder, config):
        """Initialize the ChainOfThoughtAgent with a client, prompt builder, and configuration.

        Args:
            client_factory (LLMClientWrapper): A factory for creating the LLM client instance.
            prompt_builder (PromptBuilder): Object to build prompts for the agent.
            config: Configuration object containing settings for the agent.
        """
        super().__init__(client_factory, prompt_builder)
        self.remember_cot = config.agent.remember_cot
        self.config = config

    def act(self, obs, prev_action=None, info=None):
        """Generate the next action using chain-of-thought reasoning based on the current observation.

        Args:
            obs (dict): The current observation in the environment.
            prev_action (str, optional): The previous action taken.

        Returns:
            LLMResponse: The response containing the final selected action.
        """
        if prev_action:
            self.prompt_builder.update_action(prev_action)

        self.prompt_builder.update_observation(obs)

        messages = self.prompt_builder.get_prompt(info=info)

        # Add CoT-specific instructions to the prompt
        env_name = self.config.envs.names.lower()
        if "babaisai" in env_name:
            cot_instructions = """
    What will you do next? Please respond in the following format:
    THINK: step-by-step reasoning
    ACTION: One valid action from the allowed set: idle, up, right, down, left
            """.strip()
        else:
            cot_instructions = """
    What will you do next? Please respond in the following format:
    THINK: step-by-step reasoning
    ACTION: One valid action from the allowed set
            """.strip()
            
        messages[-1].content += "\n\n" + cot_instructions
        
        # Generate the CoT reasoning
        cot_reasoning = self.client.generate(messages)
        
        # print("messages:\n", messages)
        # print("---")
        
        # Extract the final answer from the CoT reasoning
        final_answer = self._extract_final_answer(cot_reasoning)
        
        # valid_a = ["idle", "up", "right", "down", "left"]
        # if final_answer.completion not in valid_a:
        #     print("="*30)
        #     print(cot_reasoning.completion)
        
        return final_answer
       
    def _extract_final_answer(self, reasoning):
        
        env_name = self.config.envs.names.lower()
        
        if "babyai" in env_name:
            return self._extract_final_answer_babyai(reasoning)
        elif "babaisai" in env_name:  
            return self._extract_final_answer_babaisai(reasoning)
        elif "crafter" in env_name:
            return self._extract_final_answer_crafter(reasoning)
        else:
            raise NotImplementedError(f"Environment {env_name} not supported in CoT agent.")
        
    def _extract_final_answer_crafter(self, reasoning):
        
        answer = copy.deepcopy(reasoning)
        answer = answer._replace(reasoning=answer.completion)
        action = answer.completion
        
        full_action = str(action)
        
        if "ACTION:" in action:
            action = action.split("ACTION:")[-1].strip()
        elif "action:" in action:
            action = action.split("action:")[-1].strip()
        elif "Action" in action:
            action = action.split("Action")[-1].strip()
            
        lower_pred_action = action.lower()
        lower_pred_action = lower_pred_action.replace("_", " ")
        action = lower_pred_action.title()
        
        if "\n" in action:
            action = action.split("\n")[0].strip()
        if action.endswith(".") or action.endswith(","):
            action = action[:-1]
        
        if action == "Move North West" or action == "Move NorthWest" or action == "Move North-West" or action == "Move Northwest":
            action = np.random.choice(["Move North", "Move West"])
        elif action == "Move South West" or action == "Move SouthWest" or action == "Move South-West" or action == "Move Southwest":
            action = np.random.choice(["Move South", "Move West"])
        elif action == "Move North East" or action == "Move NorthEast" or action == "Move North-East" or action == "Move Northeast":
            action = np.random.choice(["Move North", "Move East"])
        elif action == "Move South East" or action == "Move SouthEast" or action == "Move South-East" or action == "Move Southeast":
            action = np.random.choice(["Move South", "Move East"])
        elif action == "Move North 1 Step" or action == "Move North 2 Steps" or action == "Move North 3 Steps":
            action = "Move North"
        elif action == "Move South 1 Step" or action == "Move South 2 Steps" or action == "Move South 3 Steps":
            action = "Move South"
        elif action == "Move East 1 Step" or action == "Move East 2 Steps" or action == "Move East 3 Steps":
            action = "Move East"
        elif action == "Move West 1 Step" or action == "Move West 2 Steps" or action == "Move West 3 Steps":
            action = "Move West"
        elif action == "Collect Stone" or action == "Mine Stone":
            action = "Do"
        elif action == "Chop Tree" or action == "Chop" or action == "Chop Trees" or action == "Cut Tree" or action == "Chop_Tree" or action == "Cut" or action == "Collect Wood":
            action = "Do"
        elif action == "Drink" or action == "Drink From Water" or action == "Drink From Lakes":
            action = "Do"
        elif action == "Mine" or action == "Collect Coal" or action == "Collect Iron" or action == "Mine Coal":
            action = "Do"
        elif action == "Defeat Zombie" or action == "Defeat Skeleton" or action == "Eat Cow" or action == "Attack" or action == "Collect Sapling" :
            action = "Do"
        elif action == "Make Table" or action == "Make Crafting Table":
            action = "Place Table"
        elif action == "Make Furnace":
            action = "Place Furnace"
            
        if "Do" in action and "(" in action:
            pattern = r'\([^)]*\)'
            action = re.sub(pattern, '', action).strip()
            
        CRAFTER_ACTION_SPACE = [
            "Move West",
            "Move East",
            "Move North",
            "Move South",
            "Do ",
            "Collect ",
            "Drink ",
            "Hit ",
            "Attack ",
            "Sleep",
            "Place ",
            "Make ",
            "Craft ",
            "Moving West",
            "Moving East",
            "Moving North",
            "Moving South",
            "Collecting ",
            "Drinking ",
            "Hitting ",
            "Attacking ",
            "Sleeping",
            "Placing ",
            "Making ",
            "Crafting ",
        ]
        
        is_valid = action in CRAFTER_ACTION_SPACE
        valid_action = action if is_valid else "idle"
        answer = answer._replace(completion=valid_action)
        
        return answer
                       
    def _extract_final_answer_babaisai(self, reasoning):
        
        answer = copy.deepcopy(reasoning)
        answer = answer._replace(reasoning=answer.completion)
        action = answer.completion
        
        full_action = str(action)
        
        if "ACTION:" in action:
            action = action.split("ACTION:")[-1].strip()
        elif "action:" in action:
            action = action.split("action:")[-1].strip()
        elif "Action" in action:
            action = action.split("Action")[-1].strip()
            
        lower_pred_action = action.lower()
        lower_pred_action = lower_pred_action.replace("_", " ")
            
        BABAISAI_ACTION_SPACE = [
            "idle",
            "up",
            "right",
            "down",
            "left",
        ]
        
        action = lower_pred_action
        
        is_valid = action in BABAISAI_ACTION_SPACE
        valid_action = action if is_valid else "idle"
        answer = answer._replace(completion=valid_action)
        
        return answer
    
    def _extract_final_answer_babyai(self, reasoning):
        
        answer = copy.deepcopy(reasoning)
        answer = answer._replace(reasoning=answer.completion)
        action = answer.completion
        
        full_action = str(action)
        
        if "ACTION:" in action:
            action = action.split("ACTION:")[-1].strip()
        elif "action:" in action:
            action = action.split("action:")[-1].strip()
        elif "Action" in action:
            action = action.split("Action")[-1].strip()
            
        lower_pred_action = action.lower()
        
        lower_pred_action = lower_pred_action.replace("_", " ")
        if lower_pred_action == "turnleft":
            lower_pred_action = "turn left"
        elif lower_pred_action == "turnright":
            lower_pred_action = "turn right"
        elif lower_pred_action == "goforward":
            lower_pred_action = "go forward"
        elif lower_pred_action == "pickup":
            lower_pred_action = "pick up"
            
        action = lower_pred_action
        
        BABYAI_ACTION_SPACE = [
            "turn left",
            "turn right",
            "go forward",
            "pick up",
            "drop",
            "toggle",
        ]
        
        is_valid = action in BABYAI_ACTION_SPACE
        valid_action = action if is_valid else "toggle"
        answer = answer._replace(completion=valid_action)
        
        return answer

    # def _extract_final_answer_crafter(self, reasoning):
    
    
    #     # import baba
    #     # BABAISAI_ACTION_SPACE = [a.name for a in baba.grid.BabaIsYouEnv.Actions]
        
    #     CRAFTER_ACTION_SPACE = [
    #         "Noop",
    #         "Move West",
    #         "Move East",
    #         "Move North",
    #         "Move South",
    #         "Do",
    #         "Sleep",
    #         "Place Stone",
    #         "Place Table",
    #         "Place Furnace",
    #         "Place Plant",
    #         "Make Wood Pickaxe",
    #         "Make Stone Pickaxe",
    #         "Make Iron Pickaxe",
    #         "Make Wood Sword",
    #         "Make Stone Sword",
    #         "Make Iron Sword",
    #     ]
        
    #     answer = copy.deepcopy(reasoning)
    #     answer = answer._replace(reasoning=answer.completion)

    #     action = answer.completion
    
    #     full_action = str(action)
        
    #     if "ACTION:" in action:
    #         action = action.split("ACTION:")[-1].strip()
    #     elif "action:" in action:
    #         action = action.split("action:")[-1].strip()
    #     elif "Action" in action:
    #         action = action.split("Action")[-1].strip()
            
    #     lower_pred_action = action.lower()
        
    #     lower_pred_action = lower_pred_action.replace("_", " ")
            
    #     action = lower_pred_action.title()
        
    #     if action == "Move North West" or action == "Move NorthWest" or action == "Move North-West" or action == "Move Northwest":
    #         action = np.random.choice(["Move North", "Move West"])
    #     elif action == "Move South West" or action == "Move SouthWest" or action == "Move South-West" or action == "Move Southwest":
    #         action = np.random.choice(["Move South", "Move West"])
    #     elif action == "Move North East" or action == "Move NorthEast" or action == "Move North-East" or action == "Move Northeast":
    #         action = np.random.choice(["Move North", "Move East"])
    #     elif action == "Move South East" or action == "Move SouthEast" or action == "Move South-East" or action == "Move Southeast":
    #         action = np.random.choice(["Move South", "Move East"])
    #     elif action == "Move North 1 Step" or action == "Move North 2 Steps" or action == "Move North 3 Steps":
    #         action = "Move North"
    #     elif action == "Move South 1 Step" or action == "Move South 2 Steps" or action == "Move South 3 Steps":
    #         action = "Move South"
    #     elif action == "Move East 1 Step" or action == "Move East 2 Steps" or action == "Move East 3 Steps":
    #         action = "Move East"
    #     elif action == "Move West 1 Step" or action == "Move West 2 Steps" or action == "Move West 3 Steps":
    #         action = "Move West"
    #     elif action == "Mine Stone" or action == "Chop Tree" or action == "Drink":
    #         action = "Do"
        
    #     is_valid = action in CRAFTER_ACTION_SPACE
    #     valid_action = action if is_valid else "idle"
        
    #     total_but_occurrences = 0
    #     for word in ["However", "different", "but", "wait", "won't", "can't", "cannot", "another"]:
    #         total_but_occurrences += full_action.lower().count(word.lower())
    #     metrics = {
    #         "behavior/valid_action_ratio": is_valid * 1.0,
    #         "behavior/backtrack_length": total_but_occurrences
    #     }
        
    #     answer = answer._replace(completion=valid_action)
        
        
    #     reasoning_text = reasoning.completion
        
    #     if "ACTION:" in reasoning_text:
    #         reasoning_text = reasoning_text.split("ACTION:")[0].strip()
    #     elif "action:" in reasoning_text:
    #         reasoning_text = reasoning_text.split("action:")[0].strip()
    #     elif "Action" in reasoning_text:
    #         reasoning_text = reasoning_text.split("Action")[0].strip()
    #     reasoning_text += "ACTION: " + valid_action
    #     self.prompt_builder.update_reasoning(reasoning_text)

    #     # if not is_valid:
    #     #     print("Invalid action detected:\n", action, "\n", reasoning.completion)
        
    #     return answer

    # def _extract_final_answer(self, reasoning):
    #     """Extract the final action from the chain-of-thought reasoning response.

    #     Args:
    #         reasoning (LLMResponse): The response containing CoT reasoning and action.

    #     Returns:
    #         LLMResponse: The response with the extracted final action.
    #     """

    #     def filter_letters(input_string):
    #         return re.sub(r"[^a-zA-Z\s:]", "", input_string)

    #     answer = copy.deepcopy(reasoning)
    #     self.prompt_builder.update_reasoning(reasoning.completion)
    #     answer = answer._replace(reasoning=answer.completion)

    #     action = answer.completion
    #     if "ACTION:" in action:
    #         action = action.split("ACTION:")[-1].strip()
    #     elif "action:" in action:
    #         action = action.split("action:")[-1].strip()
    #     elif "Action" in action:
    #         action = action.split("Action")[-1].strip()
        
    #     lower_pred_action = action.lower()
    #     lower_pred_action = lower_pred_action.replace("_", " ")
    #     lower_pred_action = lower_pred_action.replace("-", " ")


    #     # if lower_pred_action == "move west south":
    #     #     if np.random.rand() < 0.5:
    #     #         lower_pred_action = "move west"
    #     #     else:
    #     #         lower_pred_action = "move south"
    #     # elif lower_pred_action == "move west north":
    #     #     if np.random.rand() < 0.5:
    #     #         lower_pred_action = "move west"
    #     #     else:
    #     #         lower_pred_action = "move north"
    #     # elif lower_pred_action == "move east south":
    #     #     if np.random.rand() < 0.5:
    #     #         lower_pred_action = "move east"
    #     #     else:
    #     #         lower_pred_action = "move south"
    #     # elif lower_pred_action == "move east north":
    #     #     if np.random.rand() < 0.5:
    #     #         lower_pred_action = "move east"
    #     #     else:
    #     #         lower_pred_action = "move north"
            
    #     action = lower_pred_action.title()
        
    #     self.language_action_space = [
    #         "Noop",
    #         "Move West",
    #         "Move East",
    #         "Move North",
    #         "Move South",
    #         "Do",
    #         "Sleep",
    #         "Place Stone",
    #         "Place Table",
    #         "Place Furnace",
    #         "Place Plant",
    #         "Make Wood Pickaxe",
    #         "Make Stone Pickaxe",
    #         "Make Iron Pickaxe",
    #         "Make Wood Sword",
    #         "Make Stone Sword",
    #         "Make Iron Sword",
    #     ]
    #     self.default_action = "Noop"
        
    #     valid_action = action if action in self.language_action_space else self.default_action
    #     # answer = answer._replace(completion=valid_action)
    #     answer = answer._replace(completion=filter_letters(answer.completion).split("ACTION:")[-1].strip())

    #     return answer
        