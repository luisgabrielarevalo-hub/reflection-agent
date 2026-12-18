from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from langgraph.graph import END, MessagesState, StateGraph

from chains import generate_chain, reflect_chain


REFLECT = "reflect"
GENERATE = "generate"

def generation_node(state: MessagesState):
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


def reflection_node(state: MessagesState):
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}


flow = StateGraph(MessagesState)
flow.add_node(GENERATE, generation_node)
flow.add_node(REFLECT, reflection_node)
flow.set_entry_point(GENERATE)


## Si hay mas de 6 nodos previos de ciclo ya termina el refinamiento del tweet
def should_continue(state: MessagesState) -> str:
    if len(state["messages"]) > 3:
        return END
    return REFLECT


flow.add_conditional_edges(GENERATE, should_continue, {END:END, REFLECT:REFLECT})
flow.add_edge(REFLECT, GENERATE)
    
app = flow.compile()

# Imprime el grafo en formato mermaid y lo guarda como un archivo PNG
app.get_graph().draw_mermaid_png(output_file_path="flow.png")

if __name__ == "__main__":
    print("Hello LangGraph")
    inputs = {
        "messages": [
            HumanMessage(
                content="""Make this tweet better:"
                                    @LangChainAI
            — newly Tool Calling feature is seriously underrated.

            After a long wait, it's  here- making the implementation of agents across different models with function calling - super easy.

            Made a video covering their newest blog post

                                  """
            )
        ]
    }
    response = app.invoke(inputs)
    print(response)