using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Net.WebSockets;
using System.Runtime.InteropServices;
using System.Xml.Schema;
using Unity.VisualScripting;
using UnityEditor.MemoryProfiler;
using UnityEngine;
//using UnityEngine.XR;

public class MNISTNetwork : MonoBehaviour
{
    [Range(1, 1000)]
    public int pInputs;
    [Range(1, 10)]
    public int pOutputs;
    [Range(1, 10)]
    public int pHiddenlayers;
    [Range(1, 200)]
    public int pNodes;
    [Range(0.001f, 1f)]
    public float pLearningRate = 0.001f;
    [Range(0.1f, 1f)]
    public float learnDecayRate = 1f;
    //zero is a normal ReLu
    public float leakStrength = 0;
    [Range(1, 500)]
    public int pEpochs;
    [Range(1f, 10000f)]
    public int TRAINnumSamples = 1000;
    [Range(1, 60000)]
    public int TESTnumSamples = 3000;
    [Range(1, 1000)]
    public int miniBatchSize;
    public TextAsset trainingSet;
    public TextAsset testingSet;
    public MeshRenderer texRenderer;



    void Start(){

        // Create an MNISTLoader instance and load the data
        // Get the MNISTLoader component attached to the same GameObject
        MNISTLoader mnistLoader = GetComponent<MNISTLoader>();    
        // Check if mnistLoader is found
        if (mnistLoader == null)
        {
            Debug.LogError("MNISTLoader component not found on the GameObject.");
            return;
        }

        //Load samples
        mnistLoader.csvFile = trainingSet;
        (float[][] TRAINinputSet, float[][] TRAINtargetSet) = mnistLoader.LoadMNISTData(TRAINnumSamples);
        mnistLoader.csvFile = testingSet;
        (float[][] TESTinputSet, float[][] TESTtargetSet) = mnistLoader.LoadMNISTData(TESTnumSamples);

        //Potentially normalize input data to [0,1]
        //Normalize(inputSet)

        //Test correct data
        //int sampleIndex = 0;
        //TestData(inputSet, sampleIndex);



        //Run the network
        float[][][] network = RunNetwork(TRAINinputSet, TRAINtargetSet, pEpochs);

        Debug.Log("=====Training Set=====");
        TestNetwork(network, TRAINinputSet, TRAINtargetSet);
        TestNetwork(network, TESTinputSet, TESTtargetSet);
        
    }

    public float[][][] RunNetwork(float[][] inputSet, float[][] targetSet, int epochs){

        if (inputSet.Length != targetSet.Length){
            Debug.LogError("INPUT SET DOES NOT MATCH TARGET SET");
        }

        //Create network
        float[][][] network = CreateNetwork(pInputs, pOutputs, pHiddenlayers, pNodes);
        //Node ouputs
        float[][] values;

        //Learning rate and error
        float learningRate = pLearningRate;

        //Train network for epoch
        for (int i = 0; i < epochs; i++){

            ShuffleData(inputSet, targetSet);


            //To measure accuracy
            int numSamples = 0;
            int numMisclassified = 0;
            float lastBatchLoss = 0;

            //Creates a smaller final batch if numSamples is undivisible
            int numMiniBatches = Mathf.CeilToInt((float)inputSet.Length / miniBatchSize);

            //For each mini batch
            for (int j = 0; j < numMiniBatches; j++){

                //Create weightDeltas (and reset them to zero)
                float[][][] weightDeltas = CreateWeightDeltas(network);
                
                //Creates a smaller final batch if numSamples is undivisible
                int currentBatchSize = (j == numMiniBatches - 1) ? inputSet.Length - j * miniBatchSize : miniBatchSize;


                //For each sample k in the minibatch
                for (int k = 0; k < currentBatchSize; k++){

                    int setIndex = k + j*miniBatchSize;

                    //Forward pass
                    values = ForwardPass(network, inputSet[setIndex]);

                    //Check classification
                    /*
                    int predictedIndex = 0;
                    int actualIndex = 0;
                    //For each output value
                    for (int index = 0; index < values[values.Length-1].Length; index++){
                        if (values[values.Length-1][index] > values[values.Length-1][predictedIndex]){
                            predictedIndex = index;
                        }
                        if (targetSet[setIndex][index] > targetSet[setIndex][actualIndex]){
                            actualIndex = index;
                        }
                    }
                    if (actualIndex != predictedIndex){
                        numMisclassified++;
                    }
                    numSamples++;
                    */
                    

                    //Backward pass (calculate average weight deltas)
                    BackPropagate(network, inputSet[setIndex], values, targetSet[setIndex], weightDeltas, (float)currentBatchSize);

                    //If last batch
                    if (j == numMiniBatches - 1){
                        lastBatchLoss += CalculateCrossEntropyLoss(values[values.Length-1], targetSet[setIndex])/currentBatchSize;
                    }
                }

                //Update weights with batch averaged weight deltas
                UpdateWeights(network, weightDeltas, learningRate);
            }

            //Average the MSE over the minibatches
            Debug.Log($"Epoch {i + 1} / {epochs}, Last Batch CEL: {lastBatchLoss}, {100f - ((float)numMisclassified/(float)numSamples* 100f)}% Accuracy: ({numSamples-numMisclassified}/{numSamples})");

            //Adjust the learning rate
            learningRate = AdjustLearningRateAdaptive(learningRate);
        }

        //Test data
        int sampleIndex = 100;
        values = ForwardPass(network, inputSet[sampleIndex]);
        TestData(inputSet, targetSet, values[values.Length-1], sampleIndex);

        return network;
    }

    public void TestNetwork(float[][][] network, float[][] inputSet, float[][] targetSet){

        //For each sample
        float[][] values;
        float numMisclassified = 0;
        for (int i = 0; i < inputSet.Length; i++){
            values = ForwardPass(network, inputSet[i]);

            //Check classification
            int predictedIndex = 0;
            int actualIndex = 0;
            //For each output value
            for (int index = 0; index < values[values.Length-1].Length; index++){
                if (values[values.Length-1][index] > values[values.Length-1][predictedIndex]){
                    predictedIndex = index;
                }
                if (targetSet[i][index] > targetSet[i][actualIndex]){
                    actualIndex = index;
                }
            }
            if (actualIndex != predictedIndex){
                numMisclassified++;
            }
        }

        float percentAccuracy = 100f - (numMisclassified/inputSet.Length*100f);
        Debug.Log(percentAccuracy + "% Accuracy: " + "(" + (inputSet.Length - numMisclassified) + "/" + inputSet.Length + ")");
    }
    public void TestData(float[][] inputSet, float[][] targetSet, float[] outputs, int sampleIndex){

        //DISPLAY SAMPLE
        Texture2D numberTexture = new Texture2D(28, 28);
        //MeshRenderer renderer = GetComponent<MeshRenderer>();
        //For each pixel x
        for(int x = 0; x < 28; x++){
            //For each pixel y
            for (int y = 0; y < 28; y++){

                float pixelColor = inputSet[sampleIndex][x+28*y];
                Color color = new Color(pixelColor, pixelColor, pixelColor);
                numberTexture.SetPixel(x, 28-y, color);
            }
        }
        numberTexture.Apply();
        //renderer.material.SetTexture("_MainTex", numberTexture);
        texRenderer.material.mainTexture = numberTexture;

        //NETWORK's GUESS
        Debug.Log("=====Target Array=====");
        for (int i = 0; i < targetSet[sampleIndex].Length; i++){
            Debug.Log((i) + ": " + targetSet[sampleIndex][i]);
        }
        Debug.Log("=====Network Array=====");
        for (int i = 0; i < outputs.Length; i++){
            Debug.Log((i) + ": " + outputs[i]);
        }
        Debug.Log("=======================");
    }

    public void ShuffleData(float[][] inputSet, float[][] targetSet)
    {
        for (int i = inputSet.Length - 1; i > 0; i--)
        {
            int j = UnityEngine.Random.Range(0, i + 1);
            // Swap inputs
            var tempInput = inputSet[i];
            inputSet[i] = inputSet[j];
            inputSet[j] = tempInput;

            // Swap targets
            var tempTarget = targetSet[i];
            targetSet[i] = targetSet[j];
            targetSet[j] = tempTarget;
        }
    }

    float AdjustLearningRateAdaptive(float learningRate)
    {
        //Learning rate decays over time
        return learningRate * learnDecayRate;
    }


    public float CalculateMSE(float[] outputs, float[] targets){

        if (outputs.Length != targets.Length){
            Debug.LogError("NETWORK OUTPUTS DO NOT MATCH TARGET");
        }

        float MSE = 0;
        for (int i = 0; i < outputs.Length; i++){
            MSE += Mathf.Pow(targets[i] - outputs[i], 2);
        }

        return MSE;
    }

    public float[][][] CreateWeightDeltas(float[][][] network){
        
        //... layers
        float[][][] weightDeltas = new float[network.Length][][];

        //For each hidden and output layer i
        for (int i = 0; i < network.Length; i++){

            //... nodes
            weightDeltas[i] = new float[network[i].Length][];

            //For each node j
            for (int j = 0; j < network[i].Length; j++){

                //... weights
                weightDeltas[i][j] = new float[network[i][j].Length];

                //For each weight k
                for (int k = 0; k < network[i][j].Length; k++){

                    //Set deltas to zero
                    weightDeltas[i][j][k] = 0;
                }
            }
        }

        return weightDeltas;
    }

    public void DisplayOutput(float[] inputs, float[][] values){

        //Display inputs
        for (int i = 0; i < inputs.Length; i++){
            Debug.Log("Input " + i + ": " + inputs[i]);
        }

        //Display outputs
        for (int i = 0; i < values[values.Length - 1].Length; i++){
            Debug.Log("Output " + i + ": " + values[values.Length - 1][i]);
        }
    }


    public void DisplayNetwork(float[][][] network){
        
        //For each layer i
        for (int i = 0; i < network.Length; i++){

            Debug.Log("=====LAYER " + i + "=====");

            //For each node j in layer i
            for (int j = 0; j < network[i].Length; j++){

                Debug.Log("NODE " + j + ":");

                //For each weight k in node j in layer i
                for (int k = 0; k < network[i][j].Length; k++){
                    Debug.Log(network[i][j][k]);
                }

                Debug.Log("\n");
            }

            Debug.Log("==========");
            Debug.Log("\n\n");
        }
    }
    

    public float[][] ForwardPass(float[][][] network, float[] inputs){
        
        //Includes hidden layers and output layer
        float[][] values = new float[network.Length][];
        
        //Num weights in first hidden layer (minus 1 bias)
        if (inputs.Length != network[0][0].Length - 1){
            Debug.LogError("ERROR: INPUTS DO NOT MATCH NETWORK");
            return values;
        }

        //Values in layer equal to number of nodes
        values[0] = new float[network[0].Length];


        //For each node j in first hidden layer
        for (int j = 0; j < network[0].Length; j++){

            float weightedSum = 0;

            //For each weight k which points to each input node
            for (int k = 0; k < network[0][j].Length - 1; k++){

                //Add weight sum from each input node
                weightedSum += inputs[k] * network[0][j][k];
            }

            //Add bias
            weightedSum += network[0][j][network[0][j].Length - 1];

            //ACTIVATION FUNCTION
            //Don't activate last layer until later
            weightedSum = (network.Length == 1)? weightedSum : Activation(weightedSum);


            //Add value at first layer, node j
            values[0][j] = weightedSum;
        }


        //For each hidden layer i after first layer and output layer
        for (int i = 1; i < network.Length; i++){

            //Values in layer equal to number of nodes
            values[i] = new float[network[i].Length];

            //For each node j in layer i
            for (int j = 0; j < network[i].Length; j++){

                float weightedSum = 0;

                //For each weight k which points to previous layer
                for (int k = 0; k < network[i][j].Length - 1; k++){

                    //Value at previous layer node k
                    //Weight at current layer node j weight k
                    weightedSum += values[i-1][k] * network[i][j][k];
                }

                //Add bias
                weightedSum += network[i][j][network[i][j].Length - 1];

                //ACTIVATION FUNCTION
                //Don't activate output layer until later
                weightedSum = (i == network.Length-1)? weightedSum : Activation(weightedSum);

                //Add value at layer i, node j
                values[i][j] = weightedSum;
            }
        }

        //Softmax activate output layer
        values[values.Length-1] = Softmax(values[values.Length-1]);


        return values;
    }

    public float Activation(float value){

        //LeakyReLu
        //leakStrength > 0;

        //ReLu
        value = (value > 0)? value: value*leakStrength;

        return value;
    }
    public float ActivationDerivative(float value)
    {
        //LeakyReLu
        //leakStrength > 0;

        // ReLU derivative
        return (value > 0) ? 1 : leakStrength;
    }


    public float FinalActivation(float value){

        //Sigmoid
        value = 1 / (1 + Mathf.Exp(-value));

        return value;
    }
    public float FinalActivationDerivative(float value)
    {
        //Sigmoid derivative
        return value * (1 - value);
    }

    public float[] Softmax(float[] logits)
    {
        float maxLogit = logits.Max(); // For numerical stability (prevent overflow)
        float[] exps = logits.Select(x => Mathf.Exp(x - maxLogit)).ToArray(); // Exponential of each logit
        float sumExps = exps.Sum(); // Sum of exponentials
        return exps.Select(x => x / sumExps).ToArray(); // Normalize to get probabilities
    }
    public float CalculateCrossEntropyLoss(float[] outputs, float[] targets)
    {
        float epsilon = 1e-10f; // Small value to avoid log(0)
        float loss = 0f;

        for (int i = 0; i < outputs.Length; i++)
        {
            // Cross-entropy loss: -target * log(output)
            loss -= targets[i] * Mathf.Log(outputs[i] + epsilon); // Add epsilon to prevent log(0)
        }

        return loss;
    }


    //Create layers
    //[]1: Network: Array of layers
    //[]2: Layer: Array of nodes
    //[]3: Node: Array of weights/bias
    public float[][][] CreateNetwork(int numInputs, int numOutputs, int numHiddenLayers, int numNodes){

        //Create a network with hiddenlayers and output
        //Input layer is put straight into first hidden layer
        float [][][] network = new float [numHiddenLayers + 1][][];


        //Create first hidden layer
        if (numHiddenLayers >= 1){
            //Creates first hidden layer with #(nodes) nodes
            network[0] = new float[numNodes][];

            //Creates weights plus 1 bias in each node
            for (int j = 0; j < numNodes; j++){
                //#(inputs) nodes in the input layer plus 1 bias
                network[0][j] = new float[numInputs + 1];
            }
        }


        //Create other hidden layers
        if (numHiddenLayers > 1){

            //Nodes have numWeights of hidden layers rather than of input layer
            for (int i = 1; i < numHiddenLayers; i++){

                //Creates a hidden layer with #(nodes) nodes
                network[i] = new float[numNodes][];

                //Creates weights plus 1 bias in each node
                for (int j = 0; j < numNodes; j++){
                    //#(nodes) nodes in the last layer
                    network[i][j] = new float[numNodes + 1];
                }
            }
        }



        //Create output layer with #(outputs) nodes
        network[numHiddenLayers] = new float[numOutputs][];
        //for each node in output layer
        for (int i = 0; i < numOutputs; i++){
            //Number of weights is equal to nodes in previous hidden layer
            network[numHiddenLayers][i] = new float[numNodes + 1];
        }


        //Initialize network weights
        network = InitializeWeights(network, numInputs, numOutputs, numHiddenLayers, numNodes);

        return network;
    }

    //Initialize Weights and Biases
    public float[][][] InitializeWeights(float[][][] network, int numInputs, int numOutputs, int numHiddenLayers, int numNodes){


        //For each node j in first hidden layer
        for (int j = 0; j < numNodes; j++){
            
            //For each weight k pointing to input nodes plus one bias
            for (int k = 0; k < numInputs + 1; k++){

                //Network at layer 0, node j, weight k
                //Sets weight between -1 and 1
                network[0][j][k] = WeightsStartingValue();
            }
        }

        //For each hidden layer i (not connected to the input layer)
        for (int i = 1; i < numHiddenLayers; i++){
            
            //For each node j in the layer
            for (int j = 0; j < numNodes; j++){

                //For each weight k pointing to previous layers plus 1 bias
                for (int k = 0; k < numNodes + 1; k++){

                    //Network at layer i, node j, weight k
                    //Sets weight between -1 and 1
                    network[i][j][k] = WeightsStartingValue();
                }
            }
        }

        
        //For each node j in the output layer
        for (int j = 0; j < numOutputs; j++){

            //For each weight k pointing to previous layers plus 1 bias
            for (int k = 0; k < numNodes + 1; k++){

                    //Network at output layer, node j, weight k
                    //Sets weight between -1 and 1
                    network[numHiddenLayers][j][k] = WeightsStartingValue();
                }
        }

        return network;
    }


    public float WeightsStartingValue(){

        float value = UnityEngine.Random.Range(-1f, 1f);
        return value;
    }


    //Network should be updated by reference
    //Calculate weight deltas
    public void BackPropagate(float[][][] network, float[] inputs, float[][] values, float[] targets, float[][][] weightDeltas, float batchSize){

        //Deltas of each node for gradients
        float[][] deltas = new float[network.Length][];
        

        //Calculate deltas for output layer
        int outputLayerIndex = network.Length - 1;
        deltas[outputLayerIndex] = new float[network[outputLayerIndex].Length];

        //For each node j in output layer
        for (int j = 0; j < network[outputLayerIndex].Length; j++){
            
            //Get output at node j
            float output = values[outputLayerIndex][j];

            // MSE Gradient: Derivative of (1/2) * (target - output)^2 is simply (output - target)
            //Get output deltas
            deltas[outputLayerIndex][j] = output - targets[j];

            //Multiply by strength of node value
            //For each weight k in the current node (not bias)
            for (int k = 0; k < network[outputLayerIndex][j].Length - 1; k++)
            {
                //Gradient descent weight update
                //Delta * strength of previous node
                weightDeltas[outputLayerIndex][j][k] +=  deltas[outputLayerIndex][j] * values[outputLayerIndex-1][k] / batchSize;
            }
            // Update bias separately
            weightDeltas[outputLayerIndex][j][network[outputLayerIndex][j].Length - 1] += deltas[outputLayerIndex][j] / batchSize;

        }



        // Calculate deltas for hidden layers (backpropagating the error)
        //For each hidden layer
        for (int i = outputLayerIndex - 1; i >= 0; i--)
        {
            //Deltas for each node in layer i
            deltas[i] = new float[network[i].Length];

            //For each node j in layer i
            for (int j = 0; j < network[i].Length; j++)
            {
                //Summed error from target backpropagated to this node
                float errorSum = 0;

                //For each node k in next layer (previous layer when backpropagating)
                for (int k = 0; k < network[i + 1].Length; k++)
                {
                    //Summed error for each weight connecting to this node
                    //Times the delta of the node it is connected to
                    errorSum += deltas[i + 1][k] * network[i + 1][k][j]; // Weight from node j to k
                }

                //Delta calculated from errorSum and activation derivative
                deltas[i][j] = errorSum * ActivationDerivative(values[i][j]);

                //Multiply by strength of node value
                //For each weight k in the current node (not bias)
                //Get the input values to this node
                float[] inputValues = (i == 0) ? inputs : values[i - 1]; // Input layer vs hidden layer
                for (int k = 0; k < network[i][j].Length - 1; k++)
                {
                    //Gradient descent weight update
                    //Delta * strength of previous node
                    weightDeltas[i][j][k] +=  deltas[i][j] * inputValues[k] / batchSize;
                }
                // Update bias separately
                weightDeltas[i][j][network[i][j].Length - 1] += deltas[i][j] / batchSize;


            }
        }
    }

    void UpdateWeights(float[][][] network, float[][][] weightDeltas, float learningRate){

        //For each hidden layer and ouput layer i
        for (int i = 0; i < network.Length; i++)
        {
            //For each node j at layer i
            for (int j = 0; j < network[i].Length; j++)
            {

                //Update each weight k in node j in layer i
                //Does not update bias
                for (int k = 0; k < network[i][j].Length - 1; k++)
                {
                    //Gradient descent weight update
                    //Weight delta * learning rate
                    network[i][j][k] -= learningRate * weightDeltas[i][j][k];
                }
                
                //Update bias term at layer i node j
                network[i][j][network[i][j].Length - 1] -= learningRate * weightDeltas[i][j][weightDeltas[i][j].Length-1]; // Bias weight
            }
        }
    }
}
