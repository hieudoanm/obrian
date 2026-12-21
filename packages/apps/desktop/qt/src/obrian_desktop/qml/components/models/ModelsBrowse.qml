import QtQuick
import QtQuick.Layouts
import ".."

// Browse view for the Models page: header, toolbar, filters, grid, states.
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

            // Header row: title + subtitle
            RowLayout {
                Layout.fillWidth: true
                spacing: 16
                ColumnLayout {
                    spacing: 4
                    Layout.fillWidth: true
                    Text {
                        text: "Models"
                        color: theme.text
                        font.pixelSize: 24
                        font.weight: Font.Bold
                        font.letterSpacing: -0.3
                    }
                    Text {
                        Layout.fillWidth: true
                        text: "Brain foundation models — install, load, and run inference."
                        color: theme.text_secondary
                        font.pixelSize: 13
                        elide: Text.ElideRight
                    }
                }
            }

            ModelsToolbar {}
            FiltersCard {}
            ModelGrid { pageWidth: root.width }

            // Error state — catalogue failed to load
            Card {
                Layout.fillWidth: true
                Layout.preferredHeight: 220
                visible: modelsCtl.catalogError !== ""
                ErrorState {
                    anchors.fill: parent
                    titleText: "Couldn't load the model catalogue"
                    messageText: modelsCtl.catalogError
                    onActionClicked: modelsCtl.refresh()
                }
            }

            // Empty state — nothing matches the filters
            Card {
                Layout.fillWidth: true
                Layout.preferredHeight: 220
                visible: modelsCtl.catalogError === "" && modelsCtl.models.length === 0
                EmptyState {
                    anchors.fill: parent
                    iconName: "models"
                    titleText: "No models found"
                    messageText: modelsCtl.emptyText
                    actionText: "Clear filters"
                    onActionClicked: modelsCtl.clearFilters()
                }
            }

            Item { Layout.preferredHeight: 24 }
        }
    }
}
