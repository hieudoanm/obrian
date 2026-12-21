import QtQuick
import QtQuick.Layouts
import "../../components"

// One pipeline step — label, spec-driven param editors, remove button.
Rectangle {
    id: card
    property var op: ({})
    implicitWidth: 360
    implicitHeight: col.implicitHeight + 20
    radius: 9
    color: theme.surface
    border.color: theme.border

    ColumnLayout {
        id: col
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Rectangle {
                width: 22; height: 22; radius: 6
                color: Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.15)
                Text {
                    anchors.centerIn: parent
                    text: String(card.op.index + 1)
                    color: theme.accent
                    font.pixelSize: 11
                    font.weight: Font.Bold
                }
            }
            Text {
                text: card.op.label || card.op.key || ""
                color: theme.text
                font.pixelSize: 12
                font.weight: Font.Medium
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            Rectangle {
                width: 20; height: 20; radius: 5
                color: rmArea.containsMouse
                       ? Qt.rgba(theme.error.r, theme.error.g, theme.error.b, 0.14)
                       : "transparent"
                Text {
                    anchors.centerIn: parent
                    text: "×"
                    color: rmArea.containsMouse ? theme.error : theme.text_muted
                    font.pixelSize: 12
                }
                MouseArea {
                    id: rmArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: workbenchCtl.removeOp(card.op.index)
                }
            }
        }

        // Param fields from the op spec
        Repeater {
            model: card.op.spec || []
            delegate: RowLayout {
                required property var modelData
                Layout.fillWidth: true
                spacing: 8
                Text {
                    text: modelData.label
                    color: theme.text_secondary
                    font.pixelSize: 11
                    Layout.preferredWidth: 150
                }
                Loader {
                    Layout.fillWidth: true
                    sourceComponent: modelData.kind === "choice" ? comboComp : inputComp
                    property var spec: modelData
                    property int opIndex: card.op.index
                    property var currentVal: (card.op.params || {})[modelData.key]
                }
            }
        }
    }

    Component {
        id: inputComp
        Input {
            text: String(parent.currentVal ?? "")
            onEditingFinished: workbenchCtl.updateOpParam(parent.opIndex, parent.spec.key, text)
            onAccepted: workbenchCtl.updateOpParam(parent.opIndex, parent.spec.key, text)
        }
    }
    Component {
        id: comboComp
        OptionCombo {
            model: parent.spec.choices || []
            optionValues: parent.spec.choices || []
            currentIndex: Math.max(0, (parent.spec.choices || []).indexOf(String(parent.currentVal)))
            onChosen: function(v) { workbenchCtl.updateOpParam(parent.opIndex, parent.spec.key, String(v)) }
        }
    }
}
