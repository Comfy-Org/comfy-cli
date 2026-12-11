from comfy_cli.cql.engine import Graph
from comfy_cli.workflow_to_api import _is_widget_input

OBJECT_INFO = {
    "Number to String": {
        "input": {"required": {"number": ["NUMBER"]}},
        "output": ["STRING"],
        "output_name": ["STRING"],
    }
}


def test_number_input_is_a_socket_in_graph_and_converter():
    port = Graph.from_object_info(OBJECT_INFO).node("Number to String").inputs[0]

    assert port.is_link
    assert _is_widget_input(["NUMBER"]) == (False, False)
