import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import ".."
import "."

// Browse view for the Experiments page: header, running hint, grid, states.
Item {
    id: root

    Flickable {
        anchors.fill: parent
        contentHeight: browseCol.implicitHeight + 48
        clip: true

        ColumnLayout {
            id: browseCol
            width: root.width - 48
            x: 24
            y: 24
            spacing: 16

            RowLayout {
                Layout.fillWidth: true
                spacing: 16
                ColumnLayout {
                    spacing: 4
                    Layout.fillWidth: true
                    Text {
                        text: "Experiments"
                        color: theme.text
                        font.pixelSize: 24
                        font.weight: Font.Bold
                        font.letterSpacing: -0.3
                    }
                    Text {
                        Layout.fillWidth: true
                        text: "Run brain models on your recordings."
                        color: theme.text_secondary
                        font.pixelSize: 13
                        elide: Text.ElideRight
                    }
                }
                Row {
                    spacing: 8
                    AppButton {
                        text: root.width > 560 ? "New experiment" : ""
                        iconName: "experiments"
                        ToolTip.visible: hovered && root.width <= 560
                        ToolTip.text: "New experiment"
                        ToolTip.delay: 300
                        onClicked: experimentsCtl.openWizard()
                    }
                    AppButton {
                        text: root.width > 560 ? "Refresh" : ""
                        iconName: "overview"
                        kind: "ghost"
                        ToolTip.visible: hovered && root.width <= 560
                        ToolTip.text: "Refresh"
                        ToolTip.delay: 300
                        onClicked: experimentsCtl.refresh()
                    }
                }
            }

            Text {
                text: experimentsCtl.running ? "Inference running…" : ""
                color: theme.accent
                font.pixelSize: 12
                visible: experimentsCtl.running
            }

            BatchPanel {}

            ResultsGrid { pageWidth: root.width }

            ComparePanel { Layout.preferredHeight: 280 }

            // Error state — results directory unreadable
            Card {
                Layout.fillWidth: true
                Layout.preferredHeight: 220
                visible: experimentsCtl.resultsError !== ""
                ErrorState {
                    anchors.fill: parent
                    titleText: "Couldn't load saved results"
                    messageText: experimentsCtl.resultsError
                    onActionClicked: experimentsCtl.refresh()
                }
            }

            // Empty state
            Card {
                Layout.fillWidth: true
                Layout.preferredHeight: 220
                visible: experimentsCtl.resultsError === "" && experimentsCtl.results.length === 0
                EmptyState {
                    anchors.fill: parent
                    iconName: "experiments"
                    titleText: "No saved results"
                    messageText: experimentsCtl.emptyText
                    actionText: "New experiment"
                    actionIconName: "experiments"
                    onActionClicked: experimentsCtl.openWizard()
                }
            }
            Item { Layout.preferredHeight: 24 }
        }
    }
}
