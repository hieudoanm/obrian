import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import ".."

// Search + filter/sort toolbar for the recordings library.
Flow {
    id: bar

    property var modOpts: ({ labels: ["Any modality"], values: [""] })
    property var fmtOptsModel: ({ labels: ["Any format"], values: [""] })
    property var statusOptsModel: ({
        labels: ["Any status", "OK", "Error", "Missing", "Not inspected"],
        values: ["", "ok", "error", "missing", "unknown"]
    })
    property var sortOptsModel: ({ labels: [], values: [] })
    property var bucketLabels: ({
        sfreq: ["Any rate", "< 64 Hz", "64–256 Hz", "> 256 Hz"],
        channels: ["Any count", "≤ 19", "20–64", "> 64"],
        duration: ["Any length", "< 1 min", "1–10 min", "> 10 min"]
    })

    function fmtOpts(raw, anyText, fmtFn) {
        var labels = [anyText]
        var values = [""]
        for (var i = 1; i < raw.length; i++) {
            labels.push(fmtFn ? fmtFn(raw[i]) : raw[i])
            values.push(raw[i])
        }
        return { labels: labels, values: values }
    }

    function rebuildFilterModels() {
        modOpts = bar.fmtOpts(recordingsLibrary.modalityFilters, "Any modality",
            function(v) { return v === "unknown" ? "Unknown" : v.toUpperCase() })
        fmtOptsModel = bar.fmtOpts(recordingsLibrary.formatFilters, "Any format",
            function(v) { return v === "unknown" ? "Unknown" : v.toUpperCase() })
        var sl = [], sv = []
        var so = recordingsLibrary.sortOptions
        for (var i = 0; i < so.length; i++) { sl.push(so[i].label); sv.push(so[i].key) }
        sortOptsModel = { labels: sl, values: sv }
    }
    Component.onCompleted: rebuildFilterModels()
    Connections {
        target: recordingsLibrary
        function onItemsChanged() { bar.rebuildFilterModels() }
    }

    function bucketOpts(bucketKey) {
        var raw = bucketKey === "sfreq" ? recordingsLibrary.sfreqBuckets
            : bucketKey === "channels" ? recordingsLibrary.channelBuckets
            : recordingsLibrary.durationBuckets
        var labels = bar.bucketLabels[bucketKey]
        return { labels: labels, values: raw }
    }

    // search row
    Flow {
        Layout.fillWidth: true
        spacing: 10
        Item { Layout.fillWidth: true }
        Input {
            id: searchInput
            Layout.preferredWidth: 280
            Layout.minimumWidth: 160
            placeholderText: "Search name, path, subject, task…"
            onTextChanged: searchDebounce.restart()
            Timer {
                id: searchDebounce
                interval: 250
                onTriggered: recordingsLibrary.setSearchText(searchInput.text)
            }
        }
    }

    // filter row
    Flow {
        Layout.fillWidth: true
        spacing: 8
        OptionCombo {
            model: bar.modOpts.labels
            optionValues: bar.modOpts.values
            implicitWidth: 130
            onChosen: function(v) { recordingsLibrary.setModalityFilter(v) }
        }
        OptionCombo {
            model: bar.fmtOptsModel.labels
            optionValues: bar.fmtOptsModel.values
            implicitWidth: 120
            onChosen: function(v) { recordingsLibrary.setFormatFilter(v) }
        }
        OptionCombo {
            model: bar.bucketOpts("sfreq").labels
            optionValues: bar.bucketOpts("sfreq").values
            implicitWidth: 120
            onChosen: function(v) { recordingsLibrary.setSfreqFilter(v) }
        }
        OptionCombo {
            model: bar.bucketOpts("channels").labels
            optionValues: bar.bucketOpts("channels").values
            implicitWidth: 110
            onChosen: function(v) { recordingsLibrary.setChannelFilter(v) }
        }
        OptionCombo {
            model: bar.bucketOpts("duration").labels
            optionValues: bar.bucketOpts("duration").values
            implicitWidth: 120
            onChosen: function(v) { recordingsLibrary.setDurationFilter(v) }
        }
        OptionCombo {
            model: bar.statusOptsModel.labels
            optionValues: bar.statusOptsModel.values
            implicitWidth: 130
            onChosen: function(v) { recordingsLibrary.setStatusFilter(v) }
        }
        Item { Layout.fillWidth: true }
        Text {
            text: recordingsLibrary.countText
            color: theme.text_muted
            font.pixelSize: 12
        }
        AppButton {
            text: "Verify files"
            iconName: "overview"
            kind: "ghost"
            onClicked: recordingsIntegrity.verifyFiles()
        }
        OptionCombo {
            model: bar.sortOptsModel.labels
            optionValues: bar.sortOptsModel.values
            implicitWidth: 150
            onChosen: function(v) { recordingsLibrary.setSort(v) }
        }
    }
}
