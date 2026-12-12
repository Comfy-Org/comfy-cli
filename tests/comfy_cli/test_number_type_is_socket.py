from comfy_cli.cql.engine import Graph
from comfy_cli.workflow_to_api import _is_widget_input

OBJECT_INFO = {
    "Number to String": {
        "input": {"required": {"number": ["NUMBER"]}},
        "output": ["STRING"],
        "output_name": ["STRING"],
    },
    "Number With Widget": {
        "input": {"required": {"number": ["NUMBER", {"widgetType": "FLOAT", "default": 1.0}]}},
        "output": ["STRING"],
        "output_name": ["STRING"],
    },
}


def test_number_input_is_a_socket_in_graph_and_converter():
    port = Graph.from_object_info(OBJECT_INFO).node("Number to String").inputs[0]

    assert port.is_link
    assert _is_widget_input(["NUMBER"]) == (False, False)


def test_number_input_with_widget_type_override_stays_a_widget():
    port = Graph.from_object_info(OBJECT_INFO).node("Number With Widget").inputs[0]

    assert not port.is_link
    assert _is_widget_input(["NUMBER", {"widgetType": "FLOAT"}]) == (True, False)
