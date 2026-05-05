# Infinite loop
#file name
python preprocess_historical.py
sleep 1
python Linear_Regression_Modelling.py
echo -e "\033[0;32mDone Linear_Regression \033[0m"  # Green color
echo
python Linear_Regression_Modelling_CV.py
echo -e "\033[0;33mDone Linear_Regression_CV \033[0m"  # Yellow color
echo
python  LSTM_Modelling.py
echo -e "\033[0;34mDone LSTM_Modelling \033[0m" # Blue color
echo
while true; do
    sleep 30m
    #file name
    python preprocess_streaming.py
    sleep 1
    python Linear_Regression_Modelling.py
    echo -e "\033[0;32mDone Linear_Regression \033[0m"  # Green color
    echo
    python Linear_Regression_Modelling_CV.py
    echo -e "\033[0;33mDone Linear_Regression_CV \033[0m"  # Yellow color
    echo
    python  LSTM_Modelling.py
    echo -e "\033[0;34mDone LSTM_Modelling \033[0m" # Blue color
    echo
    echo "Done All Modelling"
done