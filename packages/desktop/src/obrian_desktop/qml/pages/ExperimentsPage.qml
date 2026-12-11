import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"

Item {
    id: page


    // -- browse view ------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: !experimentsCtl.detailVisible

        Flickable {
            anchors.fill: parent
            contentHeight: browseCol.implicitHeight + 48
            clip: true

            ColumnLayout {
                id: browseCol
                width: page.width - 48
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
                        text: page.width > 560 ? "New experiment" : ""
                        iconName: "experiments"
                        ToolTip.visible: hovered && page.width <= 560
                        ToolTip.text: "New experiment"
                        ToolTip.delay: 300
                        onClicked: experimentsCtl.openWizard()
                    }
                    AppButton {
                        text: page.width > 560 ? "Refresh" : ""
                        iconName: "overview"
                        kind: "ghost"
                        ToolTip.visible: hovered && page.width <= 560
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

            // Results card grid — 3 → 2 → 1 columns
            Rectangle {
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
                columns: page.width > 980 ? 3 : page.width > 620 ? 2 : 1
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

    // -- detail view --------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: experimentsCtl.detailVisible

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 24
            spacing: 14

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
                            text: "Experiments"
                            color: theme.accent
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                        }
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: experimentsCtl.selectResult(-1)
                    }
                }
                Text {
                    text: experimentsCtl.detail.title
                    color: theme.text
                    font.pixelSize: 20
                    font.weight: Font.Bold
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
            }

            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 16
                    spacing: 12
                    Text {
                        text: experimentsCtl.detail.meta
                        color: theme.text_secondary
                        font.pixelSize: 13
                        font.family: "monospace"
                        wrapMode: Text.WrapAnywhere
                        Layout.fillWidth: true
                    }
                    Text {
                        text: experimentsCtl.detail.prov
                        color: theme.text_muted
                        font.pixelSize: 12
                        wrapMode: Text.WrapAnywhere
                        Layout.fillWidth: true
                    }
                    Item { Layout.fillWidth: true }
                    Row {
                        spacing: 8
                        AppButton {
                            text: "Open .obrian bundle…"
                            iconName: "experiments"
                            kind: "ghost"
                            onClicked: bundleOpenDialog.open()
                        }
                        AppButton {
                            text: "Export copy…"
                            iconName: "models"
                            onClicked: exportDialog.open()
                        }
                    }
                }
            }
        }
    }

    // -- new experiment wizard -------------------------------------------------------
    Dialog {
        id: wizard
        anchors.centerIn: parent
        modal: true
        standardButtons: Dialog.NoButton
        width: Math.min(560, page.width - 60)
        padding: 18
        background: Rectangle {
            radius: 12
            color: theme.surface
            border.color: theme.border
        }
        header: Text {
            text: "New experiment"
            color: theme.text
            font.pixelSize: 16
            font.weight: Font.DemiBold
            padding: 4
        }
        contentItem: Flickable {
            contentHeight: wizardCol.implicitHeight
            clip: true
            ColumnLayout {
                id: wizardCol
                width: wizard.availableWidth
                spacing: 14

                // Recording
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 5
                    Text { text: "Recording"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                    ComboBox {
                        Layout.fillWidth: true
                        model: experimentsCtl.recOptions
                        textRole: "name"
                        valueRole: "id"
                        currentIndex: -1
                        onActivated: function(index) { experimentsCtl.setWizardRec(currentValue) }
                        contentItem: Text {
                            text: parent.displayText
                            color: parent.currentIndex >= 0 ? theme.text : theme.text_muted
                            font.pixelSize: 13
                            verticalAlignment: Text.AlignVCenter
                            leftPadding: 10
                        }
                        background: Rectangle {
                            radius: 7
                            color: theme.surface_alt
                            border.color: theme.border
                        }
                    }
                }

                // Model
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 5
                    Text { text: "Model (installed)"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                    ComboBox {
                        Layout.fillWidth: true
                        model: experimentsCtl.modelOptions
                        textRole: "name"
                        valueRole: "id"
                        currentIndex: -1
                        onActivated: function(index) { experimentsCtl.setWizardModel(currentValue) }
                        contentItem: Text {
                            text: parent.displayText
                            color: parent.currentIndex >= 0 ? theme.text : theme.text_muted
                            font.pixelSize: 13
                            verticalAlignment: Text.AlignVCenter
                            leftPadding: 10
                        }
                        background: Rectangle {
                            radius: 7
                            color: theme.surface_alt
                            border.color: theme.border
                        }
                    }
                }

                // Compatibility
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 5
                    visible: experimentsCtl.wizardCompat !== "" || experimentsCtl.wizardProgress !== ""
                    Text { text: "Compatibility"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                    Text {
                        text: experimentsCtl.wizardProgress !== "" ? experimentsCtl.wizardProgress : experimentsCtl.wizardCompat
                        color: theme.text_secondary
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                    }
                }

                // Device
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 5
                    Text { text: "Device"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                    ComboBox {
                        Layout.fillWidth: true
                        model: ["auto", "cpu", "mps", "cuda"]
                        currentIndex: Math.max(0, ["auto", "cpu", "mps", "cuda"].indexOf(experimentsCtl.wizardDevice))
                        onActivated: function(index) { experimentsCtl.setWizardDevice(currentText) }
                        contentItem: Text {
                            text: parent.displayText
                            color: theme.text
                            font.pixelSize: 13
                            verticalAlignment: Text.AlignVCenter
                            leftPadding: 10
                        }
                        background: Rectangle {
                            radius: 7
                            color: theme.surface_alt
                            border.color: theme.border
                        }
                    }
                }

                // Output dir
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 5
                    Text { text: "Output directory"; color: theme.text_muted; font.pixelSize: 12; font.weight: Font.DemiBold }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Input {
                            Layout.fillWidth: true
                            text: experimentsCtl.wizardOutput
                            onTextChanged: experimentsCtl.setWizardOutput(text)
                        }
                        AppButton {
                            text: "…"
                            kind: "ghost"
                            onClicked: outputDirDialog.open()
                        }
                    }
                }

                // Buttons
                Row {
                    Layout.alignment: Qt.AlignRight
                    spacing: 8
                    AppButton { text: "Cancel"; kind: "ghost"; enabled: !experimentsCtl.running; onClicked: experimentsCtl.closeWizard() }
                    AppButton {
                        text: experimentsCtl.running ? "Running…" : "Run inference"
                        enabled: !experimentsCtl.running
                        onClicked: experimentsCtl.run()
                    }
                }
            }
        }
    }

    // Keep wizard open state in sync with controller
    Connections {
        target: experimentsCtl
        function onWizardChanged() {
            if (experimentsCtl.wizardVisible && !wizard.visible) wizard.open()
            if (!experimentsCtl.wizardVisible && wizard.visible) wizard.close()
        }
    }
}