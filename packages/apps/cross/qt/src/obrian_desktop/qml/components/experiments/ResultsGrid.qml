import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import ".."

// Responsive grid of saved .obrian result cards.
Rectangle {
    id: root
    property real pageWidth: 0

    Layout.fillWidth: true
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
            model: experimentsCtl.results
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
                            text: modelData.model
                            color: theme.text
                            font.pixelSize: 14
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Badge { text: "result"; kind: "neutral" }
                        CheckBox {
                            checked: experimentsCtl.compareColumns.some(function(c) { return c.index === index; })
                            onClicked: experimentsCtl.toggleCompareResult(index)
                            ToolTip.visible: hovered
                            ToolTip.text: "Include in comparison (max 4)"
                        }
                    }
                    Text {
                        text: modelData.shape
                        color: theme.text_muted
                        font.pixelSize: 12
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        text: modelData.duration + " · " + modelData.file
                        color: theme.text_muted
                        font.pixelSize: 11
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                }
                MouseArea {
                    id: cardArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: experimentsCtl.selectResult(index)
                }
            }
        }
    }
}
