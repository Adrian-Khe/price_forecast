from price_forecast.main import main


def test_main_prints_tool_description(capsys):
    # capsys captures what main() prints to stdout
    main()

    captured = capsys.readouterr()
    expected = "This tool forecasts hourly French power load, solar, wind and price.\n"
    assert captured.out == expected
