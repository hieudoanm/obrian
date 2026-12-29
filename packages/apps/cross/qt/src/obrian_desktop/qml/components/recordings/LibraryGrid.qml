import QtQuick
import QtQuick.Layouts
import ".."

// Recording card grid + empty / no-match states.
ColumnLayout {
    id: gridRoot
    property real viewportWidth: 1280

    Card {
        Layout.fillWidth: true
        Layout.preferredHeight: 200
        visible: recordingsLibrary.isEmpty
        EmptyState {
            anchors.fill: parent
            iconName: "recordings"
            titleText: "No recordings yet"
            messageText: "Import .npy, .fif, .edf, .vhdr, .snirf or other supported formats — or drop files anywhere on this page."
            actionText: "Import recording"
            actionIconName: "recordings"
            onActionClicked: recordingsTransfer.requestImport()
        }
    }

    Text {
        Layout.fillWidth: true
        visible: !recordingsLibrary.isEmpty && recordingsLibrary.items.length === 0
        text: "No recordings match the current filters."
        color: theme.text_muted
        font.pixelSize: 13
        horizontalAlignment: Text.AlignHCenter
        topPadding: 30
    }

    Rectangle {
        Layout.fillWidth: true
        visible: recordingsLibrary.items.length > 0
        radius: 10
        color: theme.line
        border.color: theme.line
        border.width: 1
        clip: true
        implicitHeight: grid.childrenRect.height + 2

        Grid {
            id: grid
            anchors.fill: parent
            anchors.margins: 1
            columns: gridRoot.viewportWidth > 980 ? 3 : gridRoot.viewportWidth > 620 ? 2 : 1
            columnSpacing: 1
            rowSpacing: 1

            Repeater {
                model: recordingsLibrary.items
                delegate: Rectangle {
                    width: Math.floor((grid.width - grid.columnSpacing * (grid.columns - 1)) / grid.columns)
                    height: cardCol.implicitHeight + 28
                    color: cardArea.containsMouse ? theme.hover : theme.bg

                    ColumnLayout {
                        id: cardCol
                        anchors.fill: parent
                        anchors.margins: 14
                        spacing: 6
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Text {
                                text: modelData.name
                                color: theme.text
                                font.pixelSize: 14
                                font.weight: Font.DemiBold
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                            Badge { text: modelData.badgeText; kind: "accent" }
                            Badge {
                                visible: modelData.missing
                                text: "missing"
                                kind: "warning"
                            }
                            Badge {
                                visible: modelData.derived
                                text: "derived"
                                kind: "neutral"
                            }
                        }
                        Text {
                            text: modelData.sub
                            color: theme.text_muted
                            font.pixelSize: 12
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            text: modelData.added
                            color: theme.text_muted
                            font.pixelSize: 11
                        }
                    }
                    MouseArea {
                        id: cardArea
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: recordingsDetail.openRecording(modelData.id)
                    }
                }
            }
        }
    }
}
