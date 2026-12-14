import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"

Item {
    id: page


    // -- browse view ------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: !modelsCtl.detailVisible

        Flickable {
            id: browseFlick
            anchors.fill: parent
            contentHeight: browseCol.implicitHeight + 48
            clip: true

            ColumnLayout {
                id: browseCol
                width: page.width - 48
                x: 24
                y: 24
                spacing: 16

                // Header row: title + count left, search right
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

                // Toolbar: sort tabs + count
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    Row {
                        spacing: 2
                        Repeater {
                            model: [
                                { key: "name", label: "Name" },
                                { key: "params", label: "Params" }
                            ]
                            delegate: Item {
                                width: tabLabel.implicitWidth + 20
                                height: 30
                                Rectangle {
                                    anchors.fill: parent
                                    radius: 0
                                    color: "transparent"
                                    Rectangle {
                                        anchors.bottom: parent.bottom
                                        width: parent.width
                                        height: 2
                                        color: sortKey === modelData.key ? theme.accent : "transparent"
                                    }
                                }
                                Text {
                                    id: tabLabel
                                    anchors.centerIn: parent
                                    text: modelData.label
                                    color: sortKey === modelData.key ? theme.text : theme.text_muted
                                    font.pixelSize: 13
                                    font.weight: sortKey === modelData.key ? Font.DemiBold : Font.Normal
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: { sortKey = modelData.key; modelsCtl.setSort(modelData.key) }
                                }
                            }
                        }
                    }
                    Text {
                        text: modelsCtl.countText
                        color: theme.text_muted
                        font.pixelSize: 12
                    }
                    Item { Layout.fillWidth: true }
                    Input {
                        id: searchInput
                        Layout.fillWidth: true
                        Layout.minimumWidth: 200
                        placeholderText: "Search models…"
                        onTextChanged: searchDebounce.restart()
                        Timer {
                            id: searchDebounce
                            interval: 250
                            onTriggered: modelsCtl.setSearchText(searchInput.text)
                        }
                    }
                }

                // Filters panel
                Card {
                    Layout.fillWidth: true
                    Layout.preferredHeight: filtersCol.implicitHeight + 24
                    ColumnLayout {
                        id: filtersCol
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 10

                        RowLayout {
                            spacing: 8
                            Text { text: "Modality"; color: theme.text_muted; font.pixelSize: 12; Layout.preferredWidth: 70 }
                            Row {
                                spacing: 6
                                Repeater {
                                    model: [
                                        { key: "", label: "All" },
                                        { key: "eeg", label: "EEG" },
                                        { key: "meg", label: "MEG" },
                                        { key: "ieeg", label: "iEEG" },
                                        { key: "fnirs", label: "fNIRS" },
                                        { key: "fmri", label: "fMRI" }
                                    ]
                                    delegate: Chip {
                                        chipText: modelData.label
                                        checked: modalityKey === modelData.key
                                        onClicked: { modalityKey = modelData.key; modelsCtl.setModality(modelData.key) }
                                    }
                                }
                            }
                        }
                        RowLayout {
                            spacing: 8
                            Text { text: "Install"; color: theme.text_muted; font.pixelSize: 12; Layout.preferredWidth: 70 }
                            Row {
                                spacing: 6
                                Repeater {
                                    model: [
                                        { key: "all", label: "All" },
                                        { key: "installed", label: "Installed" },
                                        { key: "not_installed", label: "Not installed" }
                                    ]
                                    delegate: Chip {
                                        chipText: modelData.label
                                        checked: statusKey === modelData.key
                                        onClicked: { statusKey = modelData.key; modelsCtl.setStatusFilter(modelData.key) }
                                    }
                                }
                            }
                        }
                    }
                }

                // Card grid — 3 → 2 → 1 columns
                Rectangle {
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
                    columns: page.width > 980 ? 3 : page.width > 620 ? 2 : 1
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

    // -- detail view --------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: modelsCtl.detailVisible

        Flickable {
            anchors.fill: parent
            contentHeight: detailCol.implicitHeight + 48
            clip: true

            ColumnLayout {
                id: detailCol
                width: Math.min(page.width - 48, 860)
                x: (page.width - width) / 2
                y: 24
                spacing: 16

                // Back + actions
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
                                text: "Models"
                                color: theme.accent
                                font.pixelSize: 13
                                font.weight: Font.DemiBold
                            }
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: modelsCtl.closeDetail()
                        }
                    }
                    Item { Layout.fillWidth: true }
                    Badge { text: modelsCtl.detail.badgeText; kind: modelsCtl.detail.badgeKind }
                }

                Text {
                    text: modelsCtl.detail.name
                    color: theme.text
                    font.pixelSize: 26
                    font.weight: Font.Bold
                }
                Text {
                    text: modelsCtl.detail.description
                    color: theme.text_secondary
                    font.pixelSize: 13
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                    visible: modelsCtl.detail.description !== ""
                }

                // Lifecycle buttons
                RowLayout {
                    spacing: 10
                    AppButton {
                        text: modelsCtl.detail.installText
                        iconName: "models"
                        enabled: modelsCtl.detail.installEnabled
                        onClicked: modelsCtl.install()
                    }
                    AppButton {
                        text: modelsCtl.detail.loadText
                        iconName: "experiments"
                        kind: "ghost"
                        enabled: modelsCtl.detail.loadEnabled
                        onClicked: modelsCtl.loadToggle()
                    }
                    AppButton {
                        text: "Remove"
                        kind: "danger"
                        enabled: modelsCtl.detail.removeEnabled
                        onClicked: modelsCtl.requestRemove()
                    }
                    Text {
                        visible: modelsCtl.detail.statusLabel !== ""
                        text: modelsCtl.detail.statusLabel
                        color: theme.text_muted
                        font.pixelSize: 12
                    }
                }

                // Info grid
                GridLayout {
                    Layout.fillWidth: true
                    columns: 2
                    columnSpacing: 24
                    rowSpacing: 12
                    Repeater {
                        model: [
                            { k: "Capabilities", v: modelsCtl.detail.capabilities },
                            { k: "Modalities", v: modelsCtl.detail.modalities },
                            { k: "Published modalities", v: modelsCtl.detail.publishedModalities },
                            { k: "Devices", v: modelsCtl.detail.devices },
                            { k: "Provider", v: modelsCtl.detail.provider },
                            { k: "Repository", v: modelsCtl.detail.repository },
                            { k: "License", v: modelsCtl.detail.license }
                        ]
                        delegate: ColumnLayout {
                            spacing: 3
                            Layout.fillWidth: true
                            visible: modelData.v !== "" && modelData.v !== undefined
                            Text { text: modelData.k; color: theme.text_muted; font.pixelSize: 11; font.weight: Font.DemiBold; Layout.fillWidth: true }
                            Text { text: modelData.v; color: theme.text; font.pixelSize: 13; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                        }
                    }
                }

                // Input contract
                Card {
                    Layout.fillWidth: true
                    Layout.preferredHeight: inputCol.implicitHeight + 24
                    ColumnLayout {
                        id: inputCol
                        anchors.fill: parent
                        anchors.margins: 14
                        spacing: 6
                        Text { text: "Input contract"; color: theme.text; font.pixelSize: 14; font.weight: Font.DemiBold }
                        Repeater {
                            model: modelsCtl.detail.inputRows
                            delegate: Text {
                                text: "• " + modelData
                                color: theme.text_secondary
                                font.pixelSize: 12
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                    }
                }

                // Compatibility check
                Card {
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

                Item { Layout.preferredHeight: 24 }
            }
        }
    }

    // filter state (page-local)
    property string sortKey: "name"
    property string modalityKey: ""
    property string statusKey: "all"
}