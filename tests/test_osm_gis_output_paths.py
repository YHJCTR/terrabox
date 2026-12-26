import numpy as np

from terrabox.toolkits import osm_gis


def test_show_index_layer_creates_parent_directory_for_output(tmp_path, monkeypatch):
    gpkg = tmp_path / "analysis.gpkg"
    gpkg.write_bytes(b"placeholder")
    output = tmp_path / "public_images" / "preview.jpg"

    class Band:
        DataType = 1

        @staticmethod
        def ReadAsArray():
            return np.array([[0.1, 0.2], [0.3, 0.4]], dtype="float32")

    class Dataset:
        @staticmethod
        def GetRasterBand(_index):
            return Band()

    class Gdal:
        @staticmethod
        def Open(_path):
            return Dataset()

        @staticmethod
        def GetDataTypeName(_data_type):
            return "Float32"

    class Plot:
        def __getattr__(self, _name):
            return lambda *_args, **_kwargs: None

        @staticmethod
        def savefig(path, **_kwargs):
            with open(path, "wb") as stream:
                stream.write(b"image")

    monkeypatch.setattr(osm_gis, "_lazy_gdal", lambda: Gdal())
    monkeypatch.setattr(osm_gis, "_lazy_plt", lambda: Plot())

    result = osm_gis.show_index_layer_handler(
        {
            "gpkg": str(gpkg),
            "layer_name": "ndvi_2018",
            "index_type": "NDVI",
            "out_file": str(output),
        },
        context=None,
        account=None,
    )

    assert result["status"] == "success"
    assert output.is_file()
