from main import main


def test_main_prints_hello(capsys):
    main()

    assert capsys.readouterr().out == "Hello from clinical-trial-match!\n"
