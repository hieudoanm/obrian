import QtQuick
import QtQuick.Layouts
import ".."

// Detail header: back link, title/badges, action buttons, missing banner.
ColumnLayout {
    id: header
    Layout.fillWidth: true
    spacing: 12

    RowLayout {
        Layout.fillWidth: true
        spacing: 10
        Item {
            Layout.preferredWidth: 110
            Layout.preferredHeight: 32
            Row {
                anchors.verticalCenter: parent.verticalCenter
                spacing: 4
                Icon { name: "chevron-left"; iconSize: 15; color: theme.accent }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Recordings"
                    color: theme.accent
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                }
            }
            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: recordingsDetail.closeDetail()
            }
        }
        ColumnLayout {
            spacing: 2
            Layout.fillWidth: true
            Text {
                text: recordingsDetail.detail.name
                color: theme.text
                font.pixelSize: 19
                font.weight: Font.Bold
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            Row {
                spacing: 8
                Badge { text: recordingsDetail.detail.modality; kind: "accent" }
                Badge { text: recordingsDetail.detail.format; kind: "neutral" }
                Badge {
                    visible: recordingsDetail.detail.derived
                    text: "derived"
                    kind: "neutral"
                }
                Badge {
                    visible: recordingsDetail.detail.missing
                    text: "file missing"
                    kind: "warning"
                }
                Text {
                    text: recordingsDetail.detail.statusText
                    color: recordingsDetail.detail.missing ? theme.warning : theme.text_muted
                    font.pixelSize: 11
                }
            }
        }
        Flow {
            Layout.alignment: Qt.AlignRight
            spacing: 6
            AppButton { text: "Compare"; kind: "ghost"; onClicked: recordingsCompare.startCompare() }
            AppButton { text: "Validate"; kind: "ghost"; onClicked: recordingsDetail.validateRecording() }
            AppButton { text: "Locate"; kind: "ghost"; onClicked: recordingsOps.requestLocate() }
            AppButton { text: "Metadata"; kind: "ghost"; onClicked: recordingsTransfer.requestExportMetadata() }
            AppButton { text: "BIDS…"; kind: "ghost"; onClicked: recordingsTransfer.requestExportBids() }
            AppButton { text: "Experiment"; kind: "ghost"; onClicked: recordingsOps.useInExperiment() }
            AppButton {
                visible: recordingsDetail.detail.missing
                text: "Relink…"
                kind: "ghost"
                onClicked: recordingsOps.requestRelink()
            }
            AppButton { text: "Remove"; kind: "danger"; onClicked: recordingsOps.requestRemove() }
        }
    }

    Rectangle {
        Layout.fillWidth: true
        visible: recordingsDetail.detail.missing
        radius: 8
        color: Qt.rgba(theme.warning.r, theme.warning.g, theme.warning.b, 0.10)
        border.color: theme.warning
        implicitHeight: missText.implicitHeight + 20
        Text {
            id: missText
            anchors.fill: parent
            anchors.margins: 10
            text: "Source file not found: " + recordingsDetail.detail.path +
                  "\nUse “Relink…” to point this entry at the moved file. The library entry and its annotations are preserved."
            color: theme.text_secondary
            font.pixelSize: 12
            wrapMode: Text.WordWrap
        }
    }
}
