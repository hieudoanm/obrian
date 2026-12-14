import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import ".."

// Runtime section: default device + models directory.
Card {
    id: root
    Layout.fillWidth: true
    Layout.preferredHeight: runtimeCol.implicitHeight + 24

    ColumnLayout {
        id: runtimeCol
        anchors.fill: parent
        anchors.margins: 14
        spacing: 12
        RowLayout {
            Layout.fillWidth: true
            spacing: 16
            Text { text: "Default device"; color: theme.text; font.pixelSize: 13; Layout.preferredWidth: 160 }
            ComboBox {
                Layout.fillWidth: true
                model: ["auto", "cpu", "mps", "cuda"]
                currentIndex: Math.max(0, ["auto", "cpu", "mps", "cuda"].indexOf(settingsCtl.device))
                onActivated: function(index) { settingsCtl.setDevice(currentText) }
                contentItem: Text {
                    text: parent.displayText
                    color: theme.text
                    font.pixelSize: 13
                    verticalAlignment: Text.AlignVCenter
                    leftPadding: 10
                }
                background: Rectangle {
                    radius: 7
                    color: theme.bg
                    border.color: theme.border
                }
            }
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 16
            Text { text: "Models directory"; color: theme.text; font.pixelSize: 13; Layout.preferredWidth: 160 }
            Text {
                Layout.fillWidth: true
                text: settingsCtl.modelsDir
                color: theme.text_muted
                font.pixelSize: 12
                font.family: "monospace"
                elide: Text.ElideMiddle
            }
        }
    }
}
