import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import Qt.labs.platform as Labs
import "components"
import "pages"

ApplicationWindow {
    id: win
    width: 1280
    height: 800
    minimumWidth: 720
    minimumHeight: 520
    visible: true
    title: "OBrian Desktop"
    color: theme.bg

    property bool sidebarCollapsed: false

    // -- layout ----------------------------------------------------------------

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // Sidebar
        Rectangle {
            Layout.fillHeight: true
            Layout.preferredWidth: win.sidebarCollapsed ? 64 : 208
            color: theme.sidebar_bg
            clip: true

            Behavior on Layout.preferredWidth { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }

            ColumnLayout {
                anchors.fill: parent
                anchors.topMargin: 12
                anchors.bottomMargin: 12
                spacing: 4

                // Collapse toggle — brain icon + OBrian label
                Item {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 40
                    Rectangle {
                        anchors.fill: parent
                        anchors.leftMargin: win.sidebarCollapsed ? 12 : 10
                        anchors.rightMargin: 10
                        radius: 7
                        color: toggleArea.containsMouse ? theme.hover : "transparent"
                        border.color: toggleArea.containsMouse ? theme.hover : "transparent"

                        Row {
                            anchors.centerIn: parent
                            spacing: 10
                            visible: !win.sidebarCollapsed
                            Icon { name: "brain"; iconSize: 18; color: theme.accent }
                            Text {
                                text: "OBrian"
                                color: theme.text
                                font.pixelSize: 15
                                font.weight: Font.Bold
                                font.letterSpacing: 0.3
                                anchors.verticalCenter: parent.verticalCenter
                            }
                        }
                        Icon {
                            visible: win.sidebarCollapsed
                            anchors.centerIn: parent
                            name: "brain"
                            iconSize: 20
                            color: theme.accent
                        }
                    }
                    MouseArea {
                        id: toggleArea
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: win.sidebarCollapsed = !win.sidebarCollapsed
                        ToolTip.visible: containsMouse && win.sidebarCollapsed
                        ToolTip.text: win.sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"
                        ToolTip.delay: 400
                    }
                }

                Item { Layout.preferredHeight: 8 }

                // Nav items
                Repeater {
                    model: [
                        { key: "overview", icon: "overview", label: "Overview" },
                        { key: "models", icon: "models", label: "Models" },
                        { key: "recordings", icon: "recordings", label: "Recordings" },
                        { key: "experiments", icon: "experiments", label: "Experiments" }
                    ]
                    delegate: NavButton {
                        Layout.fillWidth: true
                        Layout.leftMargin: win.sidebarCollapsed ? 12 : 10
                        Layout.rightMargin: 10
                        Layout.preferredHeight: 38
                        navKey: modelData.key
                        iconName: modelData.icon
                        label: modelData.label
                        active: app.currentPage === modelData.key
                        collapsed: win.sidebarCollapsed
                    }
                }

                Item { Layout.fillHeight: true }

                NavButton {
                    Layout.fillWidth: true
                    Layout.leftMargin: win.sidebarCollapsed ? 12 : 10
                    Layout.rightMargin: 10
                    Layout.preferredHeight: 38
                    navKey: "settings"
                    iconName: "settings"
                    label: "Settings"
                    active: app.currentPage === "settings"
                    collapsed: win.sidebarCollapsed
                }
            }
        }

        // Content column
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            StackLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: ["overview", "models", "recordings", "experiments", "settings"].indexOf(app.currentPage)

                OverviewPage {}
                ModelsPage {}
                RecordingsPage {}
                ExperimentsPage {}
                SettingsPage {}
            }

            // Status bar
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 30
                color: theme.sidebar_bg
                Rectangle {
                    anchors.top: parent.top
                    width: parent.width
                    height: 1
                    color: theme.line
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.left: parent.left
                    anchors.leftMargin: 16
                    text: app.statusMessage
                    color: theme.text_muted
                    font.pixelSize: 12
                }
            }
        }
    }

    // -- dialogs -----------------------------------------------------------------

    Connections {
        target: app
        function onMessageRequested(title, body) {
            msgDialog.title = title
            msgDialog.messageText = body
            msgDialog.open()
        }
        function onThemeChanged() {
            // Theme colors bind automatically via NOTIFY; nothing else needed.
        }
    }

    Dialog {
        id: msgDialog
        property string messageText: ""
        anchors.centerIn: parent
        modal: true
        standardButtons: Dialog.Ok
        background: Rectangle {
            radius: 10
            color: theme.surface
            border.color: theme.border
        }
        header: Text {
            text: msgDialog.title
            color: theme.text
            font.pixelSize: 15
            font.weight: Font.DemiBold
            padding: 16
        }
        contentItem: Text {
            text: msgDialog.messageText
            color: theme.text_secondary
            font.pixelSize: 13
            wrapMode: Text.WordWrap
            width: Math.min(420, win.width - 80)
        }
    }

    Connections {
        target: modelsCtl
        function onErrorOccurred(msg) { app.notify("Models", msg) }
        function onRemoveRequested(id) {
            removeDialog.itemName = id
            removeDialog.open()
        }
    }

    Connections {
        target: recordingsCtl
        function onImportRequested() { importDialog.open() }
        function onErrorOccurred(msg) { app.notify("Recordings", msg) }
        function onRemoveRequested(id) {
            recRemoveDialog.itemName = "this recording"
            recRemoveDialog.open()
        }
        function onExportRequested(kind, json, suggestedName) {
            recordingExportDialog.title = "Export " + kind
            recordingExportDialog.open()
        }
        function onRelinkRequested(id) { relinkDialog.open() }
        function onDeriveDialogRequested() { deriveDialog.open() }
    }

    Connections {
        target: experimentsCtl
        function onErrorOccurred(msg) { app.notify("Experiments", msg) }
        function onNotifyRequested(title, body) {
            msgDialog.title = title
            msgDialog.messageText = body
            msgDialog.open()
        }
    }

    // Confirm-remove dialogs
    ConfirmDialog {
        id: removeDialog
        dialogTitle: "Remove model"
        message: "Remove " + itemName + " from disk? This cannot be undone."
        dangerText: "Remove"
        onConfirmed: modelsCtl.confirmRemove()
    }
    ConfirmDialog {
        id: recRemoveDialog
        dialogTitle: "Remove recording"
        message: "Remove " + itemName + " from the library? The file on disk is not deleted."
        dangerText: "Remove"
        onConfirmed: recordingsCtl.confirmRemove()
    }

    // Import recording — pick a file, then probe metadata
    Labs.FileDialog {
        id: importDialog
        title: "Import recording"
        fileMode: Labs.FileDialog.OpenFile
        nameFilters: ["Neuro data (*.npy *.npz *.fif *.edf *.bdf *.vhdr *.snirf *.nir *.hdr)", "All files (*)"]
        onAccepted: recordingsCtl.probeImport(selectedFile)
    }

    // Import probe confirmation — shows probed metadata before registering
    Dialog {
        id: probeDialog
        anchors.centerIn: parent
        modal: true
        standardButtons: Dialog.NoButton
        property string pName: ""
        property string pModality: ""
        property string pSfreq: ""
        property string pCh: ""
        property string pDur: ""
        property string pFmt: ""
        background: Rectangle { radius: 10; color: theme.surface; border.color: theme.border }
        header: Text {
            text: "Import recording"
            color: theme.text; font.pixelSize: 15; font.weight: Font.DemiBold; padding: 16
        }
        contentItem: Column {
            spacing: 14
            Grid {
                columns: 2
                columnSpacing: 24
                rowSpacing: 8
                Repeater {
                    model: [
                        { k: "Name", v: probeDialog.pName },
                        { k: "Modality", v: probeDialog.pModality },
                        { k: "Sampling rate", v: probeDialog.pSfreq },
                        { k: "Channels", v: probeDialog.pCh },
                        { k: "Duration", v: probeDialog.pDur },
                        { k: "Format", v: probeDialog.pFmt }
                    ]
                    delegate: Row {
                        spacing: 8
                        Text { text: modelData.k; color: theme.text_muted; font.pixelSize: 12; width: 90 }
                        Text { text: modelData.v; color: theme.text; font.pixelSize: 13 }
                    }
                }
            }
            Row {
                anchors.right: parent.right
                spacing: 8
                AppButton { text: "Cancel"; kind: "ghost"; onClicked: probeDialog.close() }
                AppButton {
                    text: "Import"
                    onClicked: { probeDialog.close(); recordingsCtl.confirmImport() }
                }
            }
        }
    }
    Connections {
        target: recordingsCtl
        function onImportProbeReady(name, modality, sfreq, ch, dur, fmt) {
            if (name === "") { probeDialog.close(); return }
            probeDialog.pName = name
            probeDialog.pModality = modality
            probeDialog.pSfreq = sfreq
            probeDialog.pCh = ch
            probeDialog.pDur = dur
            probeDialog.pFmt = fmt
            probeDialog.open()
        }
    }

    // Relink a library entry whose file moved
    Labs.FileDialog {
        id: relinkDialog
        title: "Relink recording — choose the moved file"
        fileMode: Labs.FileDialog.OpenFile
        nameFilters: ["Neuro data (*.npy *.npz *.fif *.edf *.bdf *.vhdr *.snirf *.nir *.hdr)", "All files (*)"]
        onAccepted: recordingsCtl.confirmRelink(selectedFile)
    }

    // Export metadata / annotations JSON produced by the recordings controller
    Labs.FileDialog {
        id: recordingExportDialog
        title: "Export JSON"
        fileMode: Labs.FileDialog.SaveFile
        nameFilters: ["JSON (*.json)"]
        onAccepted: recordingsCtl.confirmExport(selectedFile)
    }

    // Save the current signal-viewer window as a derived .npy recording
    Labs.FileDialog {
        id: deriveDialog
        title: "Save window as derived recording"
        fileMode: Labs.FileDialog.SaveFile
        nameFilters: ["NumPy array (*.npy)"]
        onAccepted: recordingsCtl.confirmDerive(selectedFile)
    }

    // Experiments wizard file pickers
    Labs.FolderDialog {
        id: outputDirDialog
        title: "Output directory"
        onAccepted: experimentsCtl.setWizardOutput(selectedFolder)
    }
    Labs.FileDialog {
        id: bundleOpenDialog
        title: "Open .obrian bundle"
        fileMode: Labs.FileDialog.OpenFile
        nameFilters: ["OBrian results (*.obrian)"]
        onAccepted: experimentsCtl.pickBundle(selectedFile)
    }
    Labs.FileDialog {
        id: exportDialog
        title: "Export result copy"
        fileMode: Labs.FileDialog.SaveFile
        nameFilters: ["OBrian results (*.obrian)"]
        onAccepted: experimentsCtl.confirmExport(selectedFile)
    }

    // -- startup splash ---------------------------------------------------------
    Rectangle {
        anchors.fill: parent
        visible: !app.ready
        color: theme.bg
        z: 100

        Column {
            anchors.centerIn: parent
            spacing: 18
            width: 320

            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                width: 72
                height: 72
                radius: 18
                color: Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.12)
                Icon {
                    anchors.centerIn: parent
                    name: "brain"
                    iconSize: 36
                    color: theme.accent
                }
            }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                text: "OBrian Desktop"
                color: theme.text
                font.pixelSize: 20
                font.weight: Font.Bold
                font.letterSpacing: -0.3
            }

            // Loading state
            Column {
                anchors.horizontalCenter: parent.horizontalCenter
                spacing: 12
                visible: app.bootError === ""
                BusyIndicator {
                    anchors.horizontalCenter: parent.horizontalCenter
                    running: true
                    palette.dark: theme.accent
                    implicitWidth: 28
                    implicitHeight: 28
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: app.statusMessage
                    color: theme.text_muted
                    font.pixelSize: 12
                }
            }

            // Error state
            Column {
                anchors.horizontalCenter: parent.horizontalCenter
                spacing: 12
                visible: app.bootError !== ""
                Icon {
                    anchors.horizontalCenter: parent.horizontalCenter
                    name: "error"
                    iconSize: 36
                    color: theme.error
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    width: parent.width
                    horizontalAlignment: Text.AlignHCenter
                    text: "Startup failed"
                    color: theme.text
                    font.pixelSize: 15
                    font.weight: Font.DemiBold
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    width: parent.width
                    horizontalAlignment: Text.AlignHCenter
                    text: app.bootError
                    color: theme.text_muted
                    font.pixelSize: 12
                    wrapMode: Text.WordWrap
                }
                AppButton {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: "Retry"
                    iconName: "overview"
                    onClicked: app.retryBootstrap()
                }
            }
        }
    }
}
