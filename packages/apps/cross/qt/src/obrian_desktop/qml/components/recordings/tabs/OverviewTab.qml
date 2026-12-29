import QtQuick
import QtQuick.Layouts
import "../.."

// Overview tab — metadata grid + validation findings.
Card {
    Layout.fillWidth: true
    implicitHeight: ovCol.implicitHeight + 32

    Flickable {
        anchors.fill: parent
        anchors.margins: 16
        contentHeight: ovCol.implicitHeight
        clip: true
        ColumnLayout {
            id: ovCol
            width: parent.width
            spacing: 14

            GridLayout {
                columns: ovCol.width > 900 ? 4 : 2
                columnSpacing: 28
                rowSpacing: 8
                Repeater {
                    model: recordingsDetail.overviewRows
                    delegate: RowLayout {
                        spacing: 8
                        Layout.minimumWidth: 200
                        Text {
                            text: modelData.k
                            color: theme.text_muted
                            font.pixelSize: 12
                            Layout.preferredWidth: 110
                        }
                        Text {
                            text: modelData.v
                            color: theme.text_secondary
                            font.pixelSize: 12
                            font.family: "monospace"
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }
                }
            }

            Column {
                width: parent.width
                spacing: 6
                Text {
                    text: "Validation"
                    color: theme.text
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                }
                Repeater {
                    model: recordingsDetail.findings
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
    }
}
