import QtQuick
import QtQuick.Layouts
import ".."

// Responsive 1/2/3-column grid of model cards.
Rectangle {
    id: root
    property real pageWidth: 0

    Layout.fillWidth: true
    visible: modelsCtl.models.length > 0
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
        columns: root.pageWidth > 980 ? 3 : root.pageWidth > 620 ? 2 : 1
        columnSpacing: 1
        rowSpacing: 1

        Repeater {
            model: modelsCtl.models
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
                        Badge { text: modelData.badgeText; kind: modelData.badgeKind }
                    }
                    Text {
                        text: modelData.sub
                        color: theme.text_muted
                        font.pixelSize: 12
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        text: modelData.modalities
                        color: theme.text_secondary
                        font.pixelSize: 12
                        font.weight: Font.Medium
                    }
                    Text {
                        text: modelData.verified
                        color: theme.text_muted
                        font.pixelSize: 11
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                        visible: modelData.verified.indexOf("none yet") === -1
                    }
                    Item { Layout.fillHeight: true }
                    Text {
                        text: modelData.footer
                        color: theme.text_muted
                        font.pixelSize: 11
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                        visible: modelData.footer !== ""
                    }
                }

                MouseArea {
                    id: cardArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: modelsCtl.openModel(modelData.id)
                }
            }
        }
    }
}
