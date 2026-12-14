import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import ".."

// Recording-picker compatibility check card.
Card {
    id: root
    Layout.fillWidth: true
    Layout.preferredHeight: compatCol.implicitHeight + 24

    ColumnLayout {
        id: compatCol
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8
        RowLayout {
            Layout.fillWidth: true
            Text { text: "Compatibility"; color: theme.text; font.pixelSize: 14; font.weight: Font.DemiBold; Layout.fillWidth: true }
            ComboBox {
                id: recCombo
                model: modelsCtl.recordings
                textRole: "name"
                valueRole: "id"
                currentIndex: -1
                implicitHeight: 30
                onActivated: function(index) { modelsCtl.checkCompat(recCombo.currentValue) }
                contentItem: Text {
                    text: recCombo.displayText
                    color: recCombo.currentIndex >= 0 ? theme.text : theme.text_muted
                    font.pixelSize: 12
                    verticalAlignment: Text.AlignVCenter
                    leftPadding: 10
                }
                background: Rectangle {
                    radius: 6
                    color: theme.surface_alt
                    border.color: theme.border
                }
            }
        }
        Repeater {
            model: modelsCtl.compatReport
            delegate: Row {
                spacing: 8
                Rectangle {
                    width: 8; height: 8; radius: 4
                    anchors.verticalCenter: parent.verticalCenter
                    color: modelData.kind === "success" ? theme.success
                        : modelData.kind === "warning" ? theme.warning
                        : modelData.kind === "error" ? theme.error : theme.text_muted
                }
                Text {
                    text: modelData.text
                    color: theme.text_secondary
                    font.pixelSize: 12
                    wrapMode: Text.WordWrap
                    width: parent.width - 16
                }
            }
        }
    }
}
