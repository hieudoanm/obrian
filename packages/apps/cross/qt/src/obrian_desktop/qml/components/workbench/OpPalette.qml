import QtQuick
import QtQuick.Layouts
import "../../components"

// Palette of available preprocessing ops — click to append to the pipeline.
Flow {
    id: flow
    spacing: 8

    Repeater {
        model: workbenchCtl.opSpecs
        delegate: AppButton {
            required property var modelData
            text: "+ " + modelData.label
            kind: "ghost"
            onClicked: workbenchCtl.addOp(modelData.key)
        }
    }
}
